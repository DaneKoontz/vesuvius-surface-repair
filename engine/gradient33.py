"""Dense registration from observed profile similarity along chart edges."""
import numpy as np
from scipy import ndimage as nd, sparse
from scipy.sparse.linalg import spsolve
from facefit import dot
import mend,track20
def differences(c,sizing,scale,sigma):
    # Compare the two endpoints at symmetric half shifts so the direction is immaterial.
    # A small zero-centered penalty keeps uninformative windows from drifting.
    c=nd.gaussian_filter(c.astype('f4'),(sigma,sigma,1.))
    lag=6;shift=np.arange(-lag,lag+1)
    if np.ndim(sizing)==0:sizing=np.full(c.shape[:2],sizing)
    lo=np.arange(-2*scale,2*scale+1);w=np.exp(-.5*(lo/scale)**2).astype('f4');w/=w.sum()
    rows=[]
    for axis in [0,1]:
        v=c.swapaxes(0,axis);u=sizing.swapaxes(0,axis)
        start=np.clip((48+.5*(u[1:]+u[:-1])).round().astype('i4'),4+2*scale,91-2*scale)
        win=np.take_along_axis(v[:-1],start[...,None]+np.arange(-2*scale-4,2*scale+5),axis=-1)
        end=np.take_along_axis(v[1:],start[...,None]+np.arange(-2*scale-4,2*scale+5),axis=-1)
        values=[]
        for k in shift:
            def pair(i,j):
                x,y=win[...,4+i:4+i+len(lo)],end[...,4+j:4+j+len(lo)]
                mx=x@w;my=y@w
                cov=(x*y)@w-mx*my
                return cov/np.sqrt(np.maximum(4.,(x*x)@w-mx*mx+16.)*np.maximum(4.,(y*y)@w-my*my+16.))
            q=k//2;v0=pair(-q,k-q)
            if k%2:v0=.5*(v0+pair(q-k,q))
            values.append(v0)
        rows.append(np.stack(values,-1).swapaxes(0,axis))
    return rows
def graph(active):
    K=np.arange(active.size).reshape(active.shape)
    a=np.r_[K[:-1].ravel(),K[:,:-1].ravel()]
    b=np.r_[K[1:].ravel(),K[:,1:].ravel()]
    return sparse.coo_matrix((np.tile([-1.,1.],len(a)),(np.repeat(np.arange(len(a)),2),np.stack((a,b),1).ravel())),shape=(len(a),active.size)).tocsr()[:,active.ravel()]
def reconstruct(b,mat,alpha=.005,tau=.06,robust=2):
    Q=graph(b['active']);x=np.arange(-6,7)
    scores=np.concatenate([p.reshape(-1,13)for p in mat])
    w=np.exp((scores-scores.max(1,keepdims=True)-alpha*x*x)/tau)
    off=(w@x)/w.sum(1)
    conf=np.clip((scores.max(1)-scores.mean(1))/.4,.07,1.)
    t=conf
    for _ in range(1+robust):
        T=Q.T.multiply(t).tocsr()
        h=spsolve(T@Q,T@off)
        t=conf/np.hypot(1.,(Q@h-off)/.6)
    a=np.zeros(b['active'].shape);a[b['active']]=h
    return track20.knot(a,b['mask'])
def measure(b,scale,sigma):
    v=mend.dense(dot(b['guarded']-b['bending'],mend.normals(b['bending']))[...,None],5)[...,0]
    return [differences(b[k],v,scale,sigma)for k in ['raw','prob']]
def combine(b,p,ct,**kw):
    return reconstruct(b,[c*ct+d*(1-ct) for c,d in zip(*p)],**kw)
