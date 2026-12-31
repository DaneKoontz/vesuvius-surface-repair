"""Finite-precision intersection screen inside one 25 x 25 chart.
We exclude vertex-sharing triangle pairs. Test both choices of cell diagonal independently.
"""
import numpy as np
from scipy.spatial import cKDTree
from facefit import norm, dot, S
from transport18 import normals4,alignment

def overlap(a,b,eps=1.e-7):
    """Separating axes for two batches of triples. Edge-normal axes handle coplanar cases."""
    ea=np.roll(a,-1,axis=1)-a;eb=np.roll(b,-1,axis=1)-b
    na=np.cross(ea[:,0],ea[:,1]);nb=np.cross(eb[:,0],eb[:,1])
    pairs=np.cross(ea[:,:,None,:],eb[:,None,:,:]).reshape(-1,9,3)
    axes=np.concatenate((na[:,None],nb[:,None],pairs,np.cross(ea,na[:,None]),np.cross(eb,nb[:,None])),1)
    size=norm(axes)
    axes/=np.maximum(size,1.e-12)[...,None]
    origin=a[:,:1,:]
    def project(t):return np.einsum('nkd,njd->nkj',t-origin,axes)
    l,r=project(a),project(b)
    div=(l.max(1)+eps<r.min(1))|(r.max(1)+eps<l.min(1))
    return ~np.any(div&(size>1.e-10),axis=1)

def intersections(p,alternate=False):
    # Construct both triangles in each cell, including the fixed chart rim.
    j=np.arange(np.prod(p.shape[:2])).reshape(p.shape[:2])
    a,b,c,d=(t.ravel() for t in (j[:-1,:-1],j[1:,:-1],j[:-1,1:],j[1:,1:]))
    faces=((a,b,d),(a,d,c)) if alternate else ((a,b,c),(d,c,b))
    ids=np.concatenate([np.stack(t,-1) for t in faces])
    pts=p.reshape(-1,3)[ids]
    low,high=pts.min(1),pts.max(1)
    mid=(low+high)/2;rad=norm(high-low)/2
    pairs=cKDTree(mid).query_pairs(2.*rad.max()+1.e-6,output_type='ndarray')
    l,r=pairs.T
    keep=np.all((low[l]<=high[r]+1.e-6)&(high[l]+1.e-6>=low[r]),1)
    l,r=l[keep],r[keep]
    other=~np.any(ids[l,:,None]==ids[r,None,:],axis=(1,2))
    l,r=l[other],r[other]
    if len(l)==0:return 0
    return int(overlap(pts[l],pts[r]).sum())

def audit(g,p):
    mask=np.ones(g.shape[:2],bool);mask[S]=False
    if not np.array_equal(g[mask],p[mask]):raise ValueError('Changed perimeter')
    cos=alignment(g,p)
    a=norm(normals4(p))/norm(normals4(g))
    def lengths(t):
        t=t[1:-1,1:-1]
        return np.concatenate([norm(np.diff(q[:,1:-1],axis=0)).ravel() for q in (t,t.swapaxes(0,1))])
    ratios=lengths(p)/lengths(g)
    return dict(min_cos=cos,min_area_ratio=float(a.min()),max_area_ratio=float(a.max()),
                edge_min=float(ratios.min()),edge_max=float(ratios.max()),
                edge95=float(np.percentile(abs(ratios-1),95)),
                contacts_a=intersections(p),contacts_b=intersections(p,True))
