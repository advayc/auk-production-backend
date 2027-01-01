"""Experimental offline PCM edit only. No donor synthesis, network, or model routing."""
import math
from numbers import Real
from pathlib import Path

from .core import EditorError, normalized_tokens
from .transplant import _read_mono, _write_mono, SAMPLE_RATE

FADE_MS=6
FADE_SAMPLES=round(FADE_MS*SAMPLE_RATE/1000)


def _fail(msg):
    raise EditorError('saved_donor_ineligible',msg)


def _hits(tokens, context):
    return [i for i in range(len(tokens)-len(context)+1) if tokens[i:i+len(context)]==context]


def _strict_words(asr, frames):
    if not isinstance(asr,dict) or not isinstance(asr.get('words'),list):
        _fail('Genuine timed ASR words required.')
    words=[]
    for item in asr['words']:
        t=normalized_tokens(item.get('word',''))
        a,b=item.get('start'),item.get('end')
        if (len(t)!=1 or any(not isinstance(x,Real) or isinstance(x,bool) or not math.isfinite(x) for x in (a,b))
            or not 0<=a<b<=frames/SAMPLE_RATE):
            _fail('Malformed, interpolated or out-of-range ASR token.')
        words.append({'word':t[0],'start':round(a*SAMPLE_RATE),'end':round(b*SAMPLE_RATE)})
    if any(w['start']>=w['end'] for w in words):
        _fail('Invalid sample-rounded token.')
    if normalized_tokens(asr.get('text',''))!=[w['word'] for w in words]:
        _fail('Timed tokens disagree with raw ASR.')
    return words


def _context_nonoverlap(words):
    if len(words)!=5 or any(a['end']>b['start'] for a,b in zip(words,words[1:])):
        _fail('Five measured nonoverlapping words required.')


def allocate_flanks(left,right,old_word,native_word):
    """Same fixed ±15% native-length proportional math as the research helper."""
    values=(left,right,old_word,native_word)
    if any(type(x) is not int or x<=0 for x in values):_fail('Positive integer lengths required.')
    k=FADE_SAMPLES
    if native_word==old_word or native_word<=2*k:_fail('Unequal native word and non-overlapping seams required.')
    length=left+old_word+right; remaining=length-native_word
    if remaining<=0:_fail('No remaining flank budget.')
    ln=round(remaining*left/(left+right));rn=remaining-ln
    if min(ln,rn)<=0:_fail('Invalid proportional flank budget.')
    net=(ln,rn);render=(ln+k,rn+k)
    nr=tuple(s/t for s,t in zip((left,right),net))
    ar=tuple(s/t for s,t in zip((left,right),render))
    if any(not .85<=q<=1.15 for q in (*nr,*ar)):_fail('Proportional flank ratios outside 15% bound.')
    if any(min(s,t)<2880 or t<=2*k for s,t in zip((left,right),render)):
        _fail('Insufficient anchored flank support.')
    if sum(render)+native_word-2*k!=length:_fail('Window arithmetic failed.')
    return {'net_flank_budgets':list(net),'flank_render_samples':list(render),
            'net_flank_ratios':list(nr),'actual_flank_fit_ratios':list(ar),
            'native_target_word_frames':native_word,'window_frames':length}


def _fit_wsola(pcm,n):
    # Exact bounded implementation, no wider-ratio mode or arbitrary search/window.
    import numpy as np
    x=np.asarray(pcm,dtype=np.float64);m=len(x)
    if n<=0 or x.ndim!=1 or not np.all(np.isfinite(x)) or not .85<=m/n<=1.15:
        _fail('Flank ratio outside registered bound.')
    if m==n:return x.copy()
    g=720;hop=360;memory=96
    if min(m,n)<4*g:_fail('Insufficient flank for WSOLA.')
    starts=np.rint(np.linspace(0,n-g,int(np.ceil((n-g)/hop))+1)).astype(int)
    taper=np.maximum(np.hanning(g),1e-8)
    acc=np.zeros(n);wt=np.zeros(n);prev=0
    for j,o in enumerate(starts):
        ideal=round(int(o)*(m-g)/(n-g))
        if j in (0,len(starts)-1):at=ideal
        else:
            lo=max(0,prev+1,ideal-memory);hi=min(m-g-1,ideal+memory)
            overlap=min(g,int(starts[j-1])+g-o)
            target=acc[o:o+overlap]/wt[o:o+overlap];target=target-target.mean()
            norm=np.linalg.norm(target);best=(-float('inf'),ideal)
            for k in range(lo,hi+1):
                segment=x[k:k+overlap];segment=segment-segment.mean()
                score=float(target@segment)/(norm*np.linalg.norm(segment)+1e-10)
                score-=.015*abs(k-ideal)/max(1,memory)
                if score>best[0]:best=score,k
            at=best[1]
            if not lo<=at<=hi:_fail('No monotonic fit around nominal clock.')
        acc[o:o+g]+=x[at:at+g]*taper;wt[o:o+g]+=taper;prev=at
    fitted=acc/wt
    if len(fitted)!=n or not np.isfinite(fitted).all():_fail('Invalid flank fit.')
    return fitted


def _apply_seams(source,lo,hi,patch):
    import numpy as np
    k=FADE_SAMPLES
    z=np.asarray(patch,dtype=float).copy()
    if not 0<=lo<hi<=len(source) or len(z)!=hi-lo or 2*k>=len(z):
        _fail('Invalid approved sample support.')
    w=(1-np.cos(np.linspace(0,np.pi,k)))/2
    z[:k]=z[:k]*w+source[lo:lo+k]*(1-w)
    z[-k:]=z[-k:]*w[::-1]+source[hi-k:hi]*(1-w[::-1])
    if not np.all(np.isfinite(z)) or np.max(z)>32767 or np.min(z)<-32768:_fail('Invalid or clipped PCM.')
    edited=source.copy();edited[lo:hi]=np.rint(z).astype(source.dtype)
    if np.array_equal(edited[lo:hi],source[lo:hi]) or not np.array_equal(edited[:lo],source[:lo]) or not np.array_equal(edited[hi:],source[hi:]):
        _fail('No actual edit or change outside authorized support.')
    return edited


def inspect_saved_donor(source_frames,donor_frames,parameters,source_asr,donor_asr,expected,*,retime_neighbors=False):
    """Validate exact words/timing and calculate support only; never modify audio."""
    old,new=map(normalized_tokens,(parameters['source_text'],expected))
    before,after=map(normalized_tokens,(parameters['segment_text'],parameters['edited_segment_text']))
    diff=[i for i,(a,b) in enumerate(zip(before,after)) if a!=b]
    if len(before)!=5 or len(after)!=5 or diff!=[2]:_fail('Exactly two reviewed unchanged words on each side of one changed token required.')
    review=parameters.get('reviewed_span_words') or {}
    ix=review.get('source_token_start')
    if type(ix) is not int or ix<0 or _hits(old,before)!=[ix] or _hits(new,after)!=[ix]:
        _fail('Reviewed word context and occurrence must be unique.')
    if new!=old[:ix]+after+old[ix+5:]:_fail('Replacement affects other source words.')
    sw,dw=_strict_words(source_asr,source_frames),_strict_words(donor_asr,donor_frames)
    if [w['word'] for w in sw]!=old:_fail('Raw full source ASR differs from checked transcript.')
    dt=[w['word'] for w in dw]
    if dt==new:di=ix;route='exact_full_donor'
    elif dt==after:di=0;route='exact_context_donor'
    else:_fail('Raw donor ASR must be the exact expected full or reviewed-context transcript.')
    measured=review.get('words') or []
    sc,dc=sw[ix:ix+5],dw[di:di+5]
    _context_nonoverlap(sc);_context_nonoverlap(dc)
    if len(measured)!=5:_fail('All five review words must carry measured timing.')
    try:
        bound=[{'word':normalized_tokens(w['word'])[0],'start':round(float(w['start'])*SAMPLE_RATE),
                'end':round(float(w['end'])*SAMPLE_RATE)} for w in measured if len(normalized_tokens(w['word']))==1]
    except (KeyError,TypeError,ValueError,OverflowError):_fail('Invalid reviewed context.')
    if bound!=sc:_fail('Fresh full source ASR timing differs from authenticated review.')
    changed=parameters.get('changed_span_words') or []
    if len(changed)!=1 or normalized_tokens(changed[0].get('word',''))!=[before[2]]:
        _fail('One authenticated changed word required.')
    lo,hi=sc[2]['start'],sc[2]['end'];dl,dh=dc[2]['start'],dc[2]['end']
    if (round(float(changed[0]['start'])*SAMPLE_RATE),round(float(changed[0]['end'])*SAMPLE_RATE))!=(lo,hi):
        _fail('Fresh changed-word timing differs from review.')
    if any(not 2*FADE_SAMPLES<q<=SAMPLE_RATE//2 for q in (hi-lo,dh-dl)):
        _fail('Word duration outside bounded short-word range.')
    outer=(sc[0]['start'],sc[-1]['end'])
    span=(round(float(parameters['segment_start_seconds'])*SAMPLE_RATE),
          round(float(parameters['segment_end_seconds'])*SAMPLE_RATE))
    if not span[0]<=outer[0]<lo<hi<outer[1]<=span[1]:_fail('Outer support is not inside exact reviewed selection.')
    proof={'route':route,'source_word_samples':[lo,hi],'donor_word_samples':[dl,dh],
           'fade_ms':6,'gain':1.,'retime_neighbors':retime_neighbors}
    if not retime_neighbors:
        if hi-lo!=dh-dl:_fail('Equal duration required; no permission to retime neighbors.')
        support=(lo,hi)
    else:
        support=outer;l,r=outer
        proof['flank_budget']=allocate_flanks(lo-l,r-hi,hi-lo,dh-dl)
    proof['authorized_samples']=list(support)
    return proof


def splice_saved_donor(source,donor,parameters,source_asr,donor_asr,expected,*,retime_neighbors=False):
    """Pure single-candidate PCM transform derived only from authenticated context."""
    import numpy as np
    v=np.asarray(source);d=np.asarray(donor)
    if any(x.ndim!=1 or x.dtype.kind!='i' or x.dtype.itemsize<2 or not len(x) or x.min()<-32768 or x.max()>32767 for x in (v,d)):
        _fail('Signed mono PCM16-scale samples required.')
    proof=inspect_saved_donor(len(v),len(d),parameters,source_asr,donor_asr,expected,
                              retime_neighbors=retime_neighbors)
    lo,hi=proof['source_word_samples'];dl,dh=proof['donor_word_samples']
    support=tuple(proof['authorized_samples']);token=d[dl:dh]
    if not retime_neighbors:
        patch=token
    else:
        l,r=support;left,right=v[l:lo],v[hi:r]
        budget=proof['flank_budget']
        lt,rt=budget['flank_render_samples'];ln,_=budget['net_flank_budgets'];k=FADE_SAMPLES
        lf,rf=_fit_wsola(left,lt),_fit_wsola(right,rt)
        w=(1-np.cos(np.linspace(0,np.pi,k)))/2
        patch=np.concatenate([lf[:-k],lf[-k:]*(1-w)+token[:k]*w,token[k:-k],
                              token[-k:]*(1-w)+rf[:k]*w,rf[k:]])
        if len(patch)!=r-l or not np.array_equal(patch[ln+k:ln+len(token)-k],token[k:-k]):
            _fail('Native target interior or frame budget changed.')
    edited=_apply_seams(v,*support,patch)
    return edited,proof


def run_saved_donor(source,donor,parameters,gate,expected,output,*,retime_neighbors=False):
    try:
        import numpy as np
    except ImportError as exc:
        raise EditorError('saved_donor_unavailable','Optional NumPy dependency missing; saved-donor route abstains.') from exc
    v,d=map(lambda p:np.asarray(_read_mono(p),dtype=np.int32),(source,donor))
    source_asr,donor_asr=gate.transcriber(source),gate.transcriber(donor)
    edited,proof=splice_saved_donor(v,d,parameters,source_asr,donor_asr,
                                    expected,retime_neighbors=retime_neighbors)
    proof.update(source_asr_text=source_asr['text'],donor_asr_text=donor_asr['text'])
    _write_mono(output,edited.astype(np.int16))
    if _read_mono(output).tolist()!=edited.tolist():_fail('Saved dry PCM differs.')
    return proof
