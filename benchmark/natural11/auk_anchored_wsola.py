"""Research fit only: fixed-size waveform similarity OLA, exact window/support."""
import numpy as np

def fit_wsola(pcm,n,sr=24000,*,research_wider_ratio=False):
    x=np.asarray(pcm,dtype=np.float64)
    m=len(x)
    lower,upper=(.775,1.225) if research_wider_ratio else (.85,1.15)
    if n<=0 or x.ndim!=1 or not np.all(np.isfinite(x)) or not lower<=m/n<=upper:
        raise ValueError('Donor must be finite mono and within the registered tempo bound')
    if m==n:return x.copy()
    g=round(.030*sr); hop=g//2; memory=round(.004*sr)
    if min(m,n)<4*g:raise ValueError('Phrase too short for reliable overlap/add')
    # Output starts are evenly distributed and include both exact end anchors.
    starts=np.rint(np.linspace(0,n-g,int(np.ceil((n-g)/hop))+1)).astype(int)
    taper=np.maximum(np.hanning(g),1e-8)
    acc=np.zeros(n); wt=np.zeros(n); prev=0
    for j,o in enumerate(starts):
        ideal=round(int(o)*(m-g)/(n-g))
        if j in (0,len(starts)-1):
            at=ideal
        else:
            lo=max(0,prev+1,ideal-memory); hi=min(m-g-1,ideal+memory)
            overlap=min(g,int(starts[j-1])+g-o)
            target=acc[o:o+overlap]/wt[o:o+overlap]
            target=target-target.mean()
            norm=np.linalg.norm(target)
            best=(-float('inf'),ideal)
            for k in range(lo,hi+1):
                segment=x[k:k+overlap]; segment=segment-segment.mean()
                score=float(target@segment)/(norm*np.linalg.norm(segment)+1e-10)
                score-=.015*abs(k-ideal)/max(1,memory)
                if score>best[0]:best=(score,k)
            at=best[1]
            if not lo<=at<=hi:raise ValueError('No monotonic fit around nominal clock')
        acc[o:o+g]+=x[at:at+g]*taper; wt[o:o+g]+=taper
        prev=at
    fitted=acc/wt
    if len(fitted)!=n or not np.isfinite(fitted).all():raise ValueError('Invalid fitted waveform')
    return fitted

def apply_seams(source,lo,hi,fitted,ms=6,sr=24000):
    """Keep surrounding context PCM exact. Source and fitted are PCM16-scale."""
    s=np.asarray(source)
    z=np.asarray(fitted,dtype=float).copy()
    if not 0<=lo<hi<=len(s) or len(z)!=hi-lo:raise ValueError('Mismatched measured support')
    k=round(ms*sr/1000)
    if k<2 or 2*k>=len(z):raise ValueError('Invalid fade')
    w=(1-np.cos(np.linspace(0,np.pi,k)))/2
    z[:k]=z[:k]*w+s[lo:lo+k]*(1-w)
    z[-k:]=z[-k:]*w[::-1]+s[hi-k:hi]*(1-w[::-1])
    if np.max(z)>32767 or np.min(z)<-32768:raise ValueError('Clipped PCM')
    y=s.copy();y[lo:hi]=np.rint(z).astype(s.dtype)
    assert np.array_equal(y[:lo],s[:lo]) and np.array_equal(y[hi:],s[hi:])
    return y
