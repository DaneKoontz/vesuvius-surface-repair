"""Local orientation control studied in Round 18V2. Uses the frozen model.
This module is intentionally separate from the deployed Round 18 tool.
"""
import numpy as np
from scipy.ndimage import maximum_filter,gaussian_filter
import transport18 as tr
from facefit import dot,S
def local(g,trial):
    if not np.isfinite(trial).all():raise ValueError('Nonfinite proposal')
    weights=np.ones((25,25))
    for i in range(14):
        p=g+(trial-g)*weights[...,None] if i else trial.copy()
        cos=dot(tr.unit(tr.normals4(g)),tr.unit(tr.normals4(p)))
        bad=(cos<.2).any(0)
        if not bad.any() and (p>0).all():return p,weights
        active=np.zeros_like(weights)
        for dy,dx in np.ndindex(2,2):
            active[1+dy:23+dy,1+dx:23+dx]+=bad
        taper=gaussian_filter(maximum_filter((active>0).astype(float),3),1.5)
        weights*=1.-.4*taper
    p,k=tr.protect(g,trial)
    return p,np.full_like(weights,k)

def raw_edge(p,ct,model):
    scores=tr.score(model,tr.features(tr.profiles(p,ct)))
    dz,support=tr.decision(scores)
    q=p.copy()
    q[S]+=tr.mend.normals(p)[S]*dz[...,None]
    return q,scores,support

def solve(g,ct,model,unconstrained=None):
    z,h,diag=tr.track(g,tr.strips(g,ct)) if unconstrained is None else unconstrained
    p,w=local(g,z)
    q,s,support=raw_edge(p,ct,model)
    r,v=local(g,q)
    for a in (p,r):
        if tr.alignment(g,a)<.2 or (a<=0).any() or (a[...,::-1]>=ct.shape).any():raise ValueError('Invalid geometry')
    return dict(track=p,proposal=r,weights_flow=w,weights_edge=v,scores=s,
                support=support,raw_edge=q,h=h,info=diag)
