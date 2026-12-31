"""A second-stage depth classifier. Learn from cached out-of-training predictions only."""
import numpy as np
from scipy import ndimage as nd
import transport18 as tr
from transport18 import Z

def inputs(scores,motion):
    if motion.shape!=(21,21) or scores.shape!=(21,21,37) or not np.isfinite(motion).all():raise ValueError('Context shape')
    z=np.broadcast_to(Z,scores.shape)
    dz,r=tr.decision(scores)
    f=[z,abs(z-2.5)]
    for scale in [0.,.8,1.7]:
        v=nd.gaussian_filter(scores,(scale,scale,1.))
        high=v.max(-1,keepdims=True)
        center=v.sum(-1,keepdims=True)
        f.extend([v,high,v-high,v/(high+.001),v/(center+.01),center])
    def add(a):f.append(a[...,None])
    def relation(b):
        q=z-b[...,None]
        f.extend([q,np.abs(q)])
    relation(dz);add(r);add(dz)
    for dist in [1.,2.5]:
        def blur(a):return nd.gaussian_filter(a,dist)
        weight=r**2
        norm=blur(weight)
        mu=blur(dz*weight)/np.maximum(norm,.0001)
        var=blur(dz**2*weight)/np.maximum(norm,.0001)-mu**2
        relation(mu);add(mu);add(dz-mu);add(var);add(norm)
    med=nd.median_filter(dz,3)
    relation(med);add(abs(med-dz))
    add(motion)
    for scale in [1.,3.]:
        b=nd.gaussian_filter(motion,scale)
        add(motion-b)
        add(np.hypot(*np.gradient(b)))
    y,x=np.indices((21,21))
    rim=np.minimum.reduce([y+1,x+1,21-y,21-x])
    add(rim);add(abs(motion));add(abs(dz));add(np.max(scores,axis=-1))
    # 48 columns so far. The last five capture competing hypotheses and local shape.
    f.extend([scores,nd.gaussian_filter1d(scores,2.,axis=-1),z+motion[...,None],
              np.abs(z+motion[...,None])])
    add(np.mean((scores>.5),axis=-1))
    arr=np.stack(np.broadcast_arrays(*f),-1).astype('f4')
    if arr.shape!=(21,21,37,53) or not np.isfinite(arr).all():raise ValueError(arr.shape)
    return arr

def predict(model,s,h):
    if model.training['variant']!='context19' or model.n_features_in_!=53:raise ValueError('Context model')
    return model.predict_proba(inputs(s,h).reshape(-1,53))[:,1].reshape(s.shape)

def choose(s,new,amount,penalty):
    # Pool decisions over signed offsets. Keep the existing cost for large layer jumps.
    d=np.abs(Z[:,None]-Z[None,:])
    utility=(d<=3.).astype(float)-penalty*(d>11.)
    pooled=nd.gaussian_filter((1-amount)*s+amount*new,(.35,.35,.55))
    return tr.mode(pooled@utility)
