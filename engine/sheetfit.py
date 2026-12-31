"""Relax a coarse sheet with a soft preference for uniform grid spacing.

Only the two boundary rings are fixed. The unknown knots may move in XYZ.
An optional anchor penalizes displacement perpendicular to a candidate sheet
and permits motion along the sheet. No fine chart observations enter the fit.
"""
import functools
import numpy as np
from scipy.optimize import minimize
from scipy import sparse
from scipy.ndimage import gaussian_filter
from facefit import dot,norm,unit,S
import mend
@functools.lru_cache(maxsize=8)
def matrices(h,w):
    jj=np.arange(h*w).reshape(h,w);ids=jj[S].ravel()
    # Each interior knot participates in horizontal, vertical and diagonal springs.
    edges=[]
    for a,b,factor in [(jj[:,:-1],jj[:,1:],1.),(jj[:-1,:],jj[1:,:],1.),
                       (jj[:-1,:-1],jj[1:,1:],np.sqrt(2.)),(jj[:-1,1:],jj[1:,:-1],np.sqrt(2.))]:
        ij=np.stack([a.ravel(),b.ravel()],1)
        ij=ij[np.isin(ij,ids).any(1)]
        edges.extend((int(u),int(v),factor) for u,v in ij)
    index=np.array([x[:2] for x in edges]);sc=np.array([x[2] for x in edges])
    E=sparse.csr_matrix((np.tile([-1.,1.],len(edges)),(np.repeat(np.arange(len(edges)),2),index.ravel())),shape=(len(edges),h*w))
    mid=jj[1:-1,1:-1].ravel()
    def op(steps,weights):
        return sparse.csr_matrix((np.tile(weights,len(mid)),(np.repeat(np.arange(len(mid)),len(steps)),(mid[:,None]+steps).ravel())),shape=(len(mid),h*w))
    L=op(np.array([-1,1,-w,w,0]),[1.,1.,1.,1.,-4.])
    B=(L.T@L).tocsr()
    return ids,E,E.T.tocsr(),sc,B
def spacing(p):
    lengths=[]
    for a in [p,p.swapaxes(0,1)]:
        lengths.extend(norm(np.diff(a[[0,1,-2,-1]],axis=1)).ravel())
    return float(np.median(lengths))
class Energy:
    def __init__(self,p,bending,normal=None,height=None,spring=0.,diag=.4,reference_step=None):
        h,w=p.shape[:2]
        self.ids,self.E,self.ET,self.sc,self.B=matrices(h,w)
        self.rest=(reference_step or spacing(p))*self.sc
        self.k=np.where(self.sc>1.,diag,1.)
        self.b=bending;self.p=p;self.start=p[S].reshape(-1,3).copy()
        self.w=np.broadcast_to(spring,p[S].shape[:2]).ravel()
        self.h=height.reshape(-1) if height is not None else None
        self.n=normal[S].reshape(-1,3) if normal is not None else None
    def __call__(self,x):
        pos=self.p.reshape(-1,3).copy()
        off=x.reshape(-1,3)
        pos[self.ids]+=off
        pos-=pos[0].copy()
        step=self.E@pos
        lengths=norm(step)
        err=lengths-self.rest
        bend=self.B@pos
        val=np.sum(self.k*err**2)+self.b*np.sum(pos*bend)
        grad=(self.ET@((self.k*err/np.maximum(lengths,1.e-8))[:,None]*step)+self.b*bend)[self.ids]
        if self.n is not None:
            e=dot(off,self.n)-self.h
            val+=np.sum(self.w*e**2)
            grad+=(self.w*e)[:,None]*self.n
        return val/2,grad.ravel()
def relax(p,bending=.02,normal=None,height=None,spring=0.,diag=.4,reference_step=None,start=None,maxiter=650):
    if not np.isfinite(p).all() or min(p.shape[:2])<6:raise ValueError('supply a complete numerical initialization')
    if (height is None)!=(normal is None):raise ValueError('need normal and height together')
    energy=Energy(p,bending,normal,height,spring,diag,reference_step)
    x=np.zeros(p[S].size) if start is None else (start[S]-p[S]).ravel()
    ans=minimize(energy,x,jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,ftol=1.e-11,gtol=1.e-4,maxcor=10))
    if not np.isfinite(ans.fun) or not np.isfinite(ans.x).all():raise ValueError('Invalid fit')
    q=p.copy();q[S]+=ans.x.reshape(q[S].shape)
    return q,dict(iterations=ans.nit,objective=ans.fun,converged=bool(ans.success),residual=np.max(abs(ans.jac)))
def tangent_move(p,n,estimate):
    diff=estimate[S]-p[S];axis=n[S]
    return diff-axis*dot(diff,axis)[...,None]
def propose(p):
    """Retry once if the optimizer exhausts its iterations or line search."""
    q,meta=relax(p,.15)
    if not meta['converged']:
        q2,m=relax(p,.15,start=q,maxiter=1300)
        if m['objective']<=meta['objective']+1.e-7:
            m['iterations']+=meta['iterations'];q,meta=q2,m
    return q,meta
