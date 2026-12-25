"""Opt-in research only: replay independently reviewed CTC frame-support hypotheses.

This module never decodes phones, determines actual acoustic boundaries, chooses
an edit, verifies an utterance or makes a candidate release-eligible. Callers
must pin the donor/source, independently verify exact current source and donor
transcripts, unique context/ordinal, frame provenance, and the final full
exported audio. Do not use for automatic production retiming.
"""
from fractions import Fraction
import numpy as np
from auk_anchored_wsola import apply_seams, fit_wsola
from auk_native_word_reallocation import allocate_flanks, FADE_SAMPLES

# Pinned wav2vec2-lv-60-espeak-cv-ft feature front end, 16 kHz input.
# Its attention is global; these supports do NOT delimit actual phones.
MODEL_RATE, PCM_RATE, STRIDE, RECEPTIVE_FIELD = 16000, 24000, 320, 400


def derive_phone_midpoint(runs, target_start, target_phones, left_phone, right_phone, donor_frames):
    """One preregistered target index; no best-interval or score search.

    Consecutive nonblank supports are supplied by independent pinned decoding.
    Adjacent lexical anchors may not overlap target support; neighboring target
    supports can overlap by the fixed convolutional receptive field.
    """
    if (type(target_start) is not int or type(donor_frames) is not int or donor_frames<=0
            or not isinstance(runs, (tuple,list)) or not isinstance(target_phones,(tuple,list)) or not target_phones):
        raise ValueError('Explicit target index, phone labels and bounded donor PCM required')
    labels=[left_phone,*target_phones,right_phone]
    if any(not isinstance(q,str) or not q.strip() for q in labels):raise ValueError('Invalid phone label')
    a,b=target_start-1,target_start+len(target_phones)+1
    if a<0 or b>len(runs):raise ValueError('Missing adjacent support')
    if any(not isinstance(q,dict) for q in runs):raise ValueError('Malformed run record')
    hits=[i for i in range(len(runs)-len(labels)+1) if [q.get('phone') for q in runs[i:i+len(labels)]]==labels]
    if hits!=[a]:raise ValueError('Adjacent target phone sequence must be exact and unique')
    selected=runs[a:b];support=[];prev=-1
    for q in selected:
        l,h=q.get('frame_start'),q.get('frame_end')
        if type(l) is not int or type(h) is not int or not 0<=l<=h or l<=prev:
            raise ValueError('Invalid, overlapping or unordered CTC frames')
        prev=h
        start=Fraction(l*STRIDE*PCM_RATE,MODEL_RATE)
        end=Fraction((h*STRIDE+RECEPTIVE_FIELD)*PCM_RATE,MODEL_RATE)
        if end>donor_frames:raise ValueError('Phone support exceeds donor PCM')
        support.append((start,end))
    ls,le=support[0];ts,te=support[1];us,ue=support[-2];rs,re=support[-1]
    if le>=ts or ue>=rs:raise ValueError('Adjacent support overlaps or touches target')
    dl=round((le+ts)/2);dh=round((ue+rs)/2);k=FADE_SAMPLES
    if dl<0 or dh>donor_frames or dh-dl<=2*k:raise ValueError('Insufficient donor window')
    if not (le<dl<dh<rs and all(dl+k<=l<h<=dh-k for l,h in support[1:-1])):
        raise ValueError('Target frame support touches fixed seam or adjacent phone')
    return dl,dh


def splice_phone_midpoint(source, donor, outer, old_word, donor_word):
    """One already-reviewed source/context interval and derived donor bounds.

    Fit original source flanks only, preserve native donor interior and outer
    sample count, no generation, no gain/timing search; caller must prove remix.
    """
    v,d=np.asarray(source),np.asarray(donor)
    if any(x.ndim!=1 or x.dtype.kind!='i' or x.dtype.itemsize<2 or not len(x)
           or x.min()<-32768 or x.max()>32767 for x in (v,d)):
        raise ValueError('Signed mono PCM16-scale input required')
    if any(not isinstance(q,(list,tuple)) or len(q)!=2 or any(type(i) is not int for i in q) for q in (outer,old_word,donor_word)):
        raise ValueError('Integral registered intervals required')
    ol,oh=outer;lo,hi=old_word;dl,dh=donor_word
    if not 0<=ol<lo<hi<oh<=len(v) or not 0<=dl<dh<=len(d):raise ValueError('Interval outside PCM support')
    left,right,token=v[ol:lo],v[hi:oh],d[dl:dh];k=FADE_SAMPLES
    proof=allocate_flanks(len(left),len(right),hi-lo,len(token));ln,rn=proof['net_flank_budgets'];lt,rt=proof['flank_render_samples']
    lfit=fit_wsola(left,lt);rfit=fit_wsola(right,rt);w=(1-np.cos(np.linspace(0,np.pi,k)))/2
    patch=np.concatenate([lfit[:-k],lfit[-k:]*(1-w)+token[:k]*w,token[k:-k],token[-k:]*(1-w)+rfit[:k]*w,rfit[k:]])
    if len(patch)!=oh-ol or not np.array_equal(patch[ln+k:ln+len(token)-k],token[k:-k]):raise ValueError('Native interior or exact window proof failed')
    edited=apply_seams(v,ol,oh,patch,ms=6)
    if not np.array_equal(edited[:ol],v[:ol]) or not np.array_equal(edited[oh:],v[oh:]):raise ValueError('PCM changed outside reviewed support')
    return edited,proof
