"""Masked chart and counterfactual boundary fits. No scroll, location, reader, or reference labels."""
import numpy as np
from scipy import ndimage as nd
from facefit import dot,norm
import mend,irregular19 as irr,track20 as tt,transport18 as tr
def ring(g,m):
    # Protect two intact rings. Temporarily withdraw real, visible shoulder points next to the hole.
    allow=np.zeros_like(m);allow[2:-2,2:-2]=True
    extra=nd.binary_dilation(m)&allow&~m
    if not extra.any():return g,m,extra
    a=g.copy();a[m|extra]=np.nan
    try:q,m2=irr.initialize(a)
    except ValueError:return g,m,np.zeros_like(extra)
    return q,m2,extra
def axes(seed,candidate):
    n=mend.normals(seed);dx=candidate-seed
    d=dot(dx,n)[...,None]*n
    return d,dx-d
def basis(g,m,ct,response,review):
    h,m2,e=ring(g,m)
    signal=tt.measurements(g,m,ct,response)
    preds,_,X=tt.predict(g,m,signal)
    preds['bending']=g
    out=dict(**preds,mask=m,risk=tt.review_score(X,review),X=X,edge=e)
    if e.any():
        semi,_,_=tt.predict(h,m2,tt.measurements(h,m2,ct,response))
        semi['bending']=h
    else:semi=preds
    for k in semi:out['edge_'+k]=semi[k]
    raw,prob,fine,c,b=signal
    # Profile evidence in the seed normal frame. These are features of the observed scan only.
    out['rawh']=tt.knot(tt.mix(fine.mean(0),c,b),m)
    out['cth']=tt.knot(tt.mix(fine.mean(0),c,c),m)
    out['detectorh']=tt.knot(b,m)
    for k,p in preds.items():
        z=mend.dense(dot(p-g,mend.normals(g))[...,None],5)[...,0]
        for chan,v in [('r',raw),('d',prob)]:
            prof=tr.lookup(v,48+z[...,None]+np.arange(-10,11))
            power=prof[...,8:13].mean(-1)
            offset=prof[...,12:17].mean(-1)-prof[...,4:9].mean(-1)
            contrast=power-.5*(prof[...,:5].mean(-1)+prof[...,-5:].mean(-1))
            imgs=[]
            for tile in [power,offset,contrast]:
                img=np.zeros(m.shape)
                img[1:-1,1:-1]=nd.gaussian_filter(tile,1.75)[::5,::5];imgs.append(img)
            out[chan+'_'+k]=np.stack(imgs,-1)
    return out
