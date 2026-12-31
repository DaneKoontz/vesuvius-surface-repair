"""Regularize the local metric on an observed sheet without replacing surrounding knots."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import sheetfit,mend
from facefit import S,unit,norm,dot
def axes(q,width):
    p=gaussian_filter(q,(width,width,0.)) if width else q
    dy,dx=np.gradient(p,axis=(0,1))
    return unit(np.cross(dy,dx))

def relax(q,c,width=1.1,spring=.3,bending=.055,diagonal=.4,prior=.0):
    # Fixed normal springs, sliding tangent coordinates. Regularize the *complete*
    # surface, not just the offsets from an arbitrary starting patch.
    n=axes(q,width)
    w=spring*(.2+1.8*c*c)
    state=sheetfit.Energy(q,bending,n,np.zeros_like(c),w,diagonal)
    def eval_pos(x):
        f,g=state(x)
        return f+.5*prior*x.dot(x),g+prior*x
    sol=minimize(eval_pos,np.zeros(q[S].size),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=320,ftol=1.e-10,gtol=1.e-4,maxcor=10))
    if not np.isfinite(sol.x).all():raise ValueError('Nonfinite solution')
    best=q.copy();best[S]+=sol.x.reshape(q[S].shape)
    return best
def decompose(q,best,width=.9):
    n=axes(best,width)[S]
    disp=(best-q)[S]
    ortho=dot(disp,n)[...,None]*n
    return disp-ortho,ortho
def cap(v,limit):
    return v*np.minimum(1.,limit/np.maximum(1.e-8,norm(v)))[...,None]
def guarded(q,delta):
    v=q.copy();n=mend.normals(q)[S]
    for scale in (1.,.5,.25,.125):
        v[S]=q[S]+scale*delta
        if np.min(dot(mend.normals(v)[S],n))>=.94 and np.all(v[S]>0):return v
    return q.copy()
def adjust(q,c,pieces,amount=1.,limit=6.,soft=0.):
    tangent,ortho=pieces
    return guarded(q,cap(tangent*amount+ortho*(soft*(1-c)**2)[...,None],limit))

def boundary_lengths(E,q,sc,falloff):
    """Estimate local rest lengths from parallel known edges near each spring midpoint."""
    from scipy.spatial.distance import cdist
    h,w=q.shape[:2]
    pos=np.moveaxis(np.indices((h,w)),0,-1).reshape(-1,2)
    src,dst=E.indices.reshape(-1,2).T
    center=.5*(pos[src]+pos[dst])
    vec=pos[dst]-pos[src]
    visible=np.ones((h,w),bool);visible[S]=False
    lengths=np.zeros(len(sc));step=sheetfit.spacing(q)
    for y,x in ((0,1),(1,0),(1,1),(1,-1)):
        use=(vec==[y,x]).all(-1)
        left=pos;right=pos+[y,x]
        inside=np.all((right>=0)&(right<[h,w]),-1)
        left,right=left[inside],right[inside]
        valid=visible[tuple(left.T)]&visible[tuple(right.T)]
        left,right=left[valid],right[valid]
        length=norm(q[tuple(left.T)]-q[tuple(right.T)])
        target=step*np.hypot(y,x)
        observed=np.clip(length,target*.92,target*1.08)
        if falloff:
            distance=cdist(center[use],.5*(left+right),'sqeuclidean')
            weight=(distance+falloff**2)**-1.5
            lengths[use]=(weight@observed)/weight.sum(-1)
        else:lengths[use]=np.median(observed)
    if np.any(lengths<=0):raise ValueError('edge direction')
    return lengths
def regional(q,c,factor=.65,falloff=4.,width=1.1,spring=.08,bend=.045,diag=.4,details=None,budget=320):
    a=sheetfit.Energy(q,bend,axes(q,width),np.zeros_like(c),spring*(.2+1.8*c*c),diag)
    a.rest+=factor*(boundary_lengths(a.E,q,a.sc,falloff)-a.rest)
    sol=minimize(a,np.zeros(q[S].size),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=budget,ftol=1.e-10,gtol=1.e-4,maxcor=10))
    if not np.isfinite(sol.x).all():raise ValueError('Nonfinite solution')
    if details is not None:
        details.update(iterations=int(sol.nit),converged=bool(sol.success),residual=float(np.max(np.abs(sol.jac))),
                       initial_cost=float(a(np.zeros(q[S].size))[0]),cost=float(sol.fun))
    best=q.copy();best[S]+=sol.x.reshape(q[S].shape)
    return best

PARAMETERS=(1.,4.,1.2,.005,.01,.25)
def repair(q,c,details=None):
    """Frozen weak_mid method. Normal coordinates stay tied to the Round 15 prediction."""
    info={} if details is None else details
    surface=regional(q,c,*PARAMETERS,details=info,budget=1600)
    if info['cost']>info['initial_cost']+1.e-6:raise ValueError('Fit increased residual energy')
    tangent,_=decompose(q,surface)
    delta=cap(.70*tangent,5.)
    p=guarded(q,delta)
    dist=norm((p-q)[S])
    info.update(peak=float(dist.max()),mean=float(dist.mean()),
        min_cosine=float(dot(mend.normals(p)[S],mend.normals(q)[S]).min()),
        backtracked=bool(np.max(np.abs((p-q)[S]-delta))>1.e-6))
    return p
