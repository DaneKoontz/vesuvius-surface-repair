"""Second-pass inspection. Check exact triangle candidates without a global maximum edge assumption."""
import numpy as np
from whole19 import positive,norm,overlap
def inspect(a,changed,pad=1.e-6):
    if changed.shape!=a.shape[:2] or not changed.any() or (changed&~positive(a)).any():raise ValueError('bad mask')
    if changed.size>2000000:raise ValueError('unsupported chart size')
    h,w=changed.shape;v=positive(a).ravel();p=np.asarray(a,dtype=float).reshape(-1,3)
    j=np.arange(h*w).reshape(h,w)
    i,b,c,d=(t.ravel() for t in (j[:-1,:-1],j[1:,:-1],j[:-1,1:],j[1:,1:]))
    hits=set();details=[]
    for turn,splits in enumerate([((i,b,c),(d,c,b)),((i,b,d),(i,d,c))]):
        idx=np.concatenate([np.stack(x,axis=1) for x in splits])
        ix=np.flatnonzero(v[idx].all(1));idx=idx[ix];use=np.flatnonzero(changed.ravel()[idx].any(1))
        if not len(use):raise ValueError('no incident face')
        f=p[idx];lo=f.min(1);hi=f.max(1)
        if norm(np.cross(f[use,1]-f[use,0],f[use,2]-f[use,0])).min()<1.e-4:raise ValueError('degenerate local triangle')
        # Every triangle, including any discontinuous triangle, is tested against the envelope of affected faces.
        # The second test uses exact per-pair axis bounds. Intersecting faces necessarily overlap in all axes.
        amin=lo[use].min(0);amax=hi[use].max(0)
        sep=np.maximum(amin-hi,lo-amax).clip(0);distance=norm(sep)
        big=norm(hi-lo)>400
        nearby=np.flatnonzero((sep<=pad).all(1))
        tests=0
        for k in range(0,len(use),32):
            ids=use[k:k+32]
            ok=((lo[ids,None,:]<=hi[nearby]+pad)&(hi[ids,None,:]+pad>=lo[nearby])).all(-1)
            aa,bb=np.nonzero(ok);x=ids[aa];y=nearby[bb]
            mask=~(idx[x,:,None]==idx[y,None,:]).any((1,2));x=x[mask];y=y[mask];tests+=len(x)
            if len(x):
                good=overlap(f[x],f[y])
                for u,z in zip(ix[x[good]],ix[y[good]]):hits.add((turn,int(min(u,z)),int(max(u,z))))
        details.append(dict(turn=turn,faces=len(idx),changed=len(use),large=int(big.sum()),nearby=len(nearby),tests=tests,
            large_near=int(big[nearby].sum()),clearance=float(distance[big].min()) if big.any() else None))
    return hits,details
