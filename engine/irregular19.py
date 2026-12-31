"""Native CT repair for an irregular interior omission. Never move an observed knot."""
import numpy as np
from scipy import sparse,ndimage as nd
from scipy.optimize import minimize
from scipy.sparse.linalg import factorized
from facefit import norm,S
import mend,rim13,sheetfit,slide16,transport18 as tr,surface19
WINDOW=48

def initialize(box):
    if box.ndim!=3 or box.shape[2]!=3 or min(box.shape[:2])<5 or max(box.shape[:2])>25:raise ValueError('Need a small XYZ patch')
    box=np.array(box,dtype=float,copy=True)
    known=np.isfinite(box).all(-1)&(box>0).all(-1)
    if not np.all(known|(((box<=0)|np.isnan(box)).all(-1))):raise ValueError('Partial or ambiguous coordinates')
    rim=np.ones_like(known);rim[S]=False
    if not known[rim].all() or known.all():raise ValueError('Need an omission and two complete surrounding rings')
    if not 17<sheetfit.spacing(box)<23:raise ValueError('Expected 20 voxel spacing')
    box[~known]=np.nan
    if max(np.nanmax(norm(np.diff(box,axis=k))) for k in (0,1))>=40:raise ValueError('Known knots are discontinuous')
    g=rim13.flex(box,known)
    if surface19.contacts(g):raise ValueError('Contact in initialization requires review')
    tr.alignment(g,g)
    return g,~known

def integrate(active):
    # Fix the zero-displacement part of the dense bilinear surface, including islands.
    idx=np.arange(active.size).reshape(active.shape)
    a=np.r_[idx[:-1].ravel(),idx[:,:-1].ravel()]
    b=np.r_[idx[1:].ravel(),idx[:,1:].ravel()]
    e=sparse.coo_matrix((np.tile([-1.,1.],len(a)),(np.repeat(np.arange(len(a)),2),
           np.stack((a,b),1).ravel())),shape=(len(a),active.size)).tocsr()[:,active.ravel()]
    if np.any(active[[0,-1]]) or np.any(active[:,[0,-1]]) or not active.any():raise ValueError('Unanchored mask')
    solver=factorized((e.T@e).tocsc())
    def solve(dy,dx):
        h=np.zeros(active.shape)
        h[active]=solver(e.T@np.r_[dy.ravel(),dx.ravel()])
        return h
    return solve

def follow(x,width,avg,solve):
    x=nd.gaussian_filter(x,(avg,avg,.9))
    u=np.arange(-width*2,width*2+1)
    weights=np.exp(-.5*(u/width)**2).astype('f4');weights/=weights.sum()
    h=np.zeros(x.shape[:2])
    for _ in range(15):
        f=tr.lookup(x,WINDOW+h[...,None]+u)
        dz=np.gradient(f,axis=-1);slopes=[]
        for k in (0,1):
            v=f.swapaxes(0,k);w=dz.swapaxes(0,k)
            grad=(w[1:]+w[:-1])/2
            dd=-((grad*(v[1:]-v[:-1]))@weights)/((grad*grad)@weights+1.)
            slopes.append((np.diff(h,axis=k)+dd.swapaxes(0,k)).clip(-5.,5.))
        h=np.clip(.2*h+.8*solve(*slopes),-32.,32.)
    return h

def measure(g,hole,ct):
    p,n=tr.coordinates(g)
    active=mend.dense(hole.astype(float)[...,None],tr.SCALE)[...,0]>1.e-9
    v,ok=ct.sample(p[...,None,:]+n[...,None,:]*np.arange(-WINDOW,WINDOW+1)[:,None])
    if not ok.all() or not np.isfinite(v).all():raise ValueError('Incomplete CT strips')
    if (v.max(-1)<=0).any():raise ValueError('Zero signal through entire profile')
    solve=integrate(active)
    a,b=[follow(v,w,s,solve) for w,s in [(8,.50),(5,.45)]]
    stride=tr.SCALE
    def sparse_map(z):
        out=np.zeros(hole.shape);out[1:-1,1:-1]=z[::stride,::stride];out[~hole]=0
        return out
    return sparse_map((a+b)*.5),sparse_map(abs(a-b))

def relaxed(g,hole,h,spring=.05,bend=.05):
    target=g+h[...,None]*mend.normals(g)
    free=np.repeat(hole[S].ravel(),3)
    E=sheetfit.Energy(target,bend,slide16.axes(target,1.2),np.zeros_like(h[S]),spring,.25)
    E.rest=slide16.boundary_lengths(E.E,target,E.sc,4.)
    def objective(x):
        u=np.zeros(free.shape);u[free]=x
        val,grad=E(u)
        return val,grad[free]
    fit=minimize(objective,np.zeros(int(free.sum())),jac=True,method='L-BFGS-B',
             options=dict(maxiter=600,ftol=1.e-11,gtol=1.e-4))
    if not fit.success or not np.isfinite(fit.fun):raise ValueError('Masked regularization failed')
    q=target.copy();q[hole]+=fit.x.reshape((-1,3))
    if not np.array_equal(q[~hole],g[~hole]):raise ValueError('Known vertex moved')
    return q

def finish(g,hole,q):
    p,info=surface19.repair(g,q,hole)
    if surface19.contacts(p) or not np.array_equal(p[~hole],g[~hole]):raise ValueError('Review surface')
    return p,info

def execute(box,ct):
    g,m=initialize(box)
    h,d=measure(g,m,ct)
    candidate,screen=finish(g,m,relaxed(g,m,h,.05))
    if np.any(candidate[...,::-1]>=ct.shape):raise ValueError('Patch lies outside native CT')
    jump=norm((candidate-g)[m])
    info=dict(unknown=int(m.sum()),mean_move=float(jump.mean()),max_move=float(jump.max()),
              scale_disagreement=float(d[m].mean()),p95_disagreement=float(np.percentile(d[m],95)),
              peak_flow=float(abs(h[m]).max()),min_cos=tr.alignment(g,candidate),**screen)
    return g,candidate,info
