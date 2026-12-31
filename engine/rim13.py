"""Diagnose discontinuities in a two-ring chart. Never replace a known input coordinate."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from facefit import S,norm
import mend,sheetfit
def connected(p):
    r=p.copy();r[S]=np.nan
    known=np.isfinite(r).all(-1)
    if known.sum()!=r.shape[0]*r.shape[1]-r[S].size//3 or not (r[known]>0).all():raise ValueError('Invalid perimeter')
    step=sheetfit.spacing(p)
    ind=np.arange(known.size).reshape(known.shape)
    starts=[];ends=[];broken=0;peak=0.
    for a,i in [(r,ind),(r.swapaxes(0,1),ind.T)]:
        dist=norm(np.diff(a,axis=0));ok=dist<=2*step
        starts.extend(i[:-1][ok]);ends.extend(i[1:][ok]);peak=max(peak,float(np.nanmax(dist)))
        broken+=int((dist>2*step).sum())
    graph=sparse.coo_matrix((np.ones(len(starts)),(starts,ends)),shape=(ind.size,)*2)
    _,labels=connected_components(graph,directed=False)
    group=labels.reshape(known.shape)
    counts=np.bincount(group[known]);keep=(group==counts.argmax())&known
    sizes=sorted((int(v) for v in counts if v),reverse=True)
    return keep,dict(sizes=sizes,max_edge=float(peak),spacing=float(step),breaks=broken,
                     discarded=int(known.sum()-keep.sum()),review_only=bool(broken))
def flex(p,keep):
    """Extend only the largest connected rim using a minimum-bending interpolation."""
    h,w=p.shape[:2]
    def D(n):return sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
    def D2(n):return D(n-1)@D(n)
    B=sparse.vstack([sparse.kron(D2(h),sparse.eye(w)),sparse.kron(sparse.eye(h),D2(w)),
                    np.sqrt(2)*sparse.kron(D(h),D(w))],format='csr')
    j=keep.ravel();U=B[:,~j]
    offset=p[keep].mean(0)
    values=p[keep]-offset
    q=p.copy()
    q[~keep]=spsolve((U.T@U).tocsc(),-U.T@(B[:,j]@values))+offset
    if not np.isfinite(q).all() or np.any(q<=0):raise ValueError('Cannot extend fragmented boundary')
    return q
def working(p):
    keep,info=connected(p)
    if info['discarded']>0:
        if info['sizes'][0]<.75*sum(info['sizes']):raise ValueError('No dominant rim. Manual segmentation needed.')
        return mend.basic(flex(p,keep))['plate'],info
    return p.copy(),info
def restore(p,trial):
    out=p.copy();out[S]=trial[S]
    return out
