"""Enclosed component detection and a chart-wide screen for non-neighbor contacts."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from triangles18v2 import overlap
from facefit import norm

def positive(a):return (a>0).all(-1)&np.isfinite(a).all(-1)
def components(a,blocked=None):
    valid=positive(a)
    if blocked is None:blocked=np.zeros_like(valid)
    if blocked.shape!=valid.shape:raise ValueError('Exclusion mask must match the full chart')
    labels,_=nd.label(~valid,np.ones((3,3)))
    ny,nx=valid.shape
    for i,(ys,xs) in enumerate(nd.find_objects(labels),1):
        y,x=ys.start,xs.start
        h,w=ys.stop-y,xs.stop-x
        if min(y,x,ny-y-h,nx-x-w)<2:continue
        cut=np.s_[y-2:y+h+2,x-2:x+w+2]
        other=np.any(~valid[cut]&(labels[cut]!=i))
        reason=('excluded' if np.any(blocked[cut]) else 'near_other_gap' if other else 'large' if max(h,w)>21 else '')
        yield dict(row=y,column=x,height=h,width=w,n=int((labels[cut]==i).sum()),skip=reason),cut

def contacts_in_chart(a,changed):
    """Any positive-area or touching pairs incident to a changed vertex, both diagonal choices.

    Tests inside a chart only. Shared vertex pairs are deliberately excluded. Indices refer to
    the whole grid, including invalid cells. Two diagonal choices are checked independently.
    """
    h,w=a.shape[:2]
    if changed.shape!=(h,w) or changed.dtype!=bool:raise ValueError('Invalid change map')
    if not changed.any():return set()
    if h*w>2_000_000:raise ValueError('Split large charts for a separate review before repair')
    valid=positive(a)
    if (changed&~valid).any():raise ValueError('Invalid replacement')
    xyz=a.astype(float).reshape(-1,3)
    j=np.arange(h*w).reshape(h,w)
    i,b,c,d=(t.ravel() for t in (j[:-1,:-1],j[1:,:-1],j[:-1,1:],j[1:,1:]))
    contacts=set()
    for turn,faces in enumerate([((i,b,c),(d,c,b)),((i,b,d),(i,d,c))]):
        ids=np.concatenate([np.stack(t,-1) for t in faces])
        index=np.flatnonzero(valid.ravel()[ids].all(-1))
        ids=ids[index];use=np.flatnonzero(changed.ravel()[ids].any(1))
        if not len(use):continue
        tri=xyz[ids];lo,hi=tri.min(1),tri.max(1)
        mid=(lo+hi)/2;r=norm(hi-lo)/2
        area=norm(np.cross(tri[use,1]-tri[use,0],tri[use,2]-tri[use,0]))
        if area.min()<1.e-4:raise ValueError('Degenerate face near repair')
        if r.max()>200:raise ValueError('Major discontinuity elsewhere in chart')
        pairs=cKDTree(mid).query_ball_point(mid[use],r[use]+r.max()+1.e-6)
        left=np.repeat(use,list(map(len,pairs)))
        right=np.concatenate(pairs).astype(np.int64)
        sel=np.all((lo[left]<=hi[right]+1e-6)&(hi[left]+1e-6>=lo[right]),1)
        left,right=left[sel],right[sel]
        sel=~np.any(ids[left,:,None]==ids[right,None,:],axis=(1,2))
        left,right=left[sel],right[sel]
        if not len(left):continue
        hits=overlap(tri[left],tri[right])
        for u,v in zip(index[left[hits]],index[right[hits]]):
            contacts.add((turn,int(min(u,v)),int(max(u,v))))
    return contacts
