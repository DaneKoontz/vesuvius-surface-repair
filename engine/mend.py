"""Fill rectangular interior holes in an XYZ chart with a two-knot intact rim.

Coordinate order is XYZ, with rows and columns indexing the surface. Native
voxel units. NumPy and SciPy only. No training or access to any ink scores.
"""
import functools
import numpy as np
from scipy import sparse,ndimage
from scipy.sparse.linalg import splu

@functools.lru_cache(maxsize=32)
def matrices(h,w):
    if min(h,w)<5 or max(h,w)>256:
        raise ValueError("Expected a small patch including two intact perimeter rows and columns")
    j=np.arange(h*w).reshape(h,w)
    inds=j[1:-1,1:-1].ravel()
    row=np.repeat(np.arange(len(inds)),5)
    col=(inds[:,None]+np.array([-w,-1,0,1,w])).ravel()
    mat=sparse.csr_matrix((np.tile([1.,1.,-4.,1.,1.],len(inds)),(row,col)),shape=(len(inds),h*w))
    unknown=j[2:-2,2:-2].ravel()
    inner=np.isin(inds,unknown)
    L=mat[:,unknown]
    return unknown,mat,L.T,inner,splu(L[inner].tocsc()),splu((L.T@L).tocsc())

def basic(rim):
    """Three position-only reconstructions, retaining both exterior rings."""
    a=np.asarray(rim,dtype=float).copy()
    if a.ndim!=3 or a.shape[2]!=3:raise ValueError("Expected rows by columns by three")
    h,w,_=a.shape
    u,L,A,inner,harmonic,flex=matrices(h,w)
    a[2:-2,2:-2]=0. # force removal even when a caller forgets to erase the interior
    known=np.ones((h,w),bool);known[2:-2,2:-2]=False
    if not np.isfinite(a).all() or not (a[known]>0).all():raise ValueError("Missing or invalid boundary")
    b=-L@a.reshape(-1,3)
    def paste(z):
        out=a.copy();out.reshape(-1,3)[u]=z
        return out
    t=(np.arange(w-4)+1.)[None,:,None]/(w-3)
    chord=a[2:-2,1:2]*(1-t)+a[2:-2,-2:-1]*t
    return dict(chord=paste(chord.reshape(-1,3)),harmonic=paste(harmonic.solve(b[inner])),
                plate=paste(flex.solve(A@b)))

def normals(a):
    dy,dx=np.gradient(a,axis=(0,1));cross=np.cross(dy,dx)
    mag=np.linalg.norm(cross,axis=-1)
    if not (mag>1e-6).all():raise ValueError("Degenerate local frame")
    return cross/mag[...,None]

def dense(a,scale):
    ys,xs=[np.arange((n-3)*scale+1)/scale+1 for n in a.shape[:2]]
    q=np.meshgrid(ys,xs,indexing='ij')
    return np.stack([ndimage.map_coordinates(u,q,order=1) for u in np.moveaxis(a,2,0)],-1)

def sweep(loss):
    """Minimum incoming cost along one ray, allowing steps of up to three voxels."""
    cost=np.zeros_like(loss)
    for i in range(1,len(loss)):
        a=cost[i-1]+loss[i-1];b=a.copy()
        for k in [1,2,3]:
            penalty=.38*k*k
            np.minimum(b[:,:-k],a[:,k:]+penalty,out=b[:,:-k])
            np.minimum(b[:,k:],a[:,:-k]+penalty,out=b[:,k:])
        cost[i]=b-b.min(1,keepdims=True)
    return cost

def aided(plate,sample):
    """Search along interpolated normals using four boundary-to-interior paths.

    sample(xyz) returns scores on [0,255] and a Boolean coverage mask. A missing
    sample is treated as no evidence. The position-only solution remains available.
    """
    scale=4
    p=dense(plate,scale);n=dense(normals(plate),scale)
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
    z=np.arange(-20,21,dtype='f4')
    a,valid=sample(p[...,None,:]+n[...,None,:]*z[:,None])
    if a.shape!=p.shape[:2]+(len(z),) or valid.shape!=a.shape:raise ValueError('Invalid field result')
    a=np.where(valid,a,0).astype('f4')/255
    if not (np.isfinite(a).all() and a.min()>=0 and a.max()<=1):raise ValueError('Score outside range')
    # Penalize unsupported changes and variations between adjacent samples.
    unary=.003*z**2-ndimage.gaussian_filter1d(a,.7,axis=-1)
    unary[[0,-1],:,:]=np.abs(z)*1.e4;unary[:,[0,-1],:]=np.abs(z)*1.e4
    cost=unary.copy()
    for x in [unary,unary.swapaxes(0,1)]:
        pairs=sweep(x)+sweep(x[::-1])[::-1]
        cost+=pairs if x is unary else pairs.swapaxes(0,1)
    def apply(delta):
        out=plate.copy();s=np.s_[scale:-scale:scale,scale:-scale:scale]
        out[2:-2,2:-2]+=delta[s][...,None]*n[s]
        return out
    local=np.where(a>=.5,np.abs(z),100.)
    idx=local.argmin(-1)
    nearest=np.where(local.min(-1)<100,z[idx],0)
    weights=np.exp(-(cost-cost.min(-1,keepdims=True))/.38)
    dz=(weights*z).sum(-1)/weights.sum(-1)
    dz=ndimage.gaussian_filter(dz,.8)
    return dict(nearest=apply(nearest),paths=apply(dz)),float(valid.mean())

def rim_support(plate,sample):
    """Fraction of first-ring samples near a predicted surface, counting missing data against."""
    p=dense(plate,4);n=dense(normals(plate),4)
    take=np.ones(p.shape[:2],bool);take[1:-1,1:-1]=False
    n=n[take];n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
    q,ok=sample(p[take,None,:]+n[:,None]*np.arange(-3,4)[:,None])
    return float(((q>=128)&ok).any(-1).mean())

def repair(rim,sample):
    """Return alternative patches and diagnostics. No coordinates outside the gap change."""
    fillings=basic(rim);plate=fillings['plate']
    extra,support=aided(plate,sample)
    fillings.update(extra)
    rim_rate=rim_support(plate,sample)
    use=bool(rim_rate>=.70 and support>=.90)
    fillings['guarded']=fillings['paths'] if use else plate
    return fillings,dict(field_coverage=support,rim_support=rim_rate,used_paths=use)
