"""Depth from translated observations on the *same* patch. No trained weights, text predictions, gap labels or IDs."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.distance import cdist
import profile22
def probe(x,v,m):
    a,b=profile22.features(x,v,m,width=6.)
    return .5*profile22.smooth(profile22.posterior((a[0]+b[0])*.5),m,.75)
def bank(x,v,m,radius=8,scale=8,mode='both'):
    rim=v&~m
    if not v[m].all() or rim.sum()<8:raise ValueError('Profile coverage')
    r=np.arange(-radius,radius+1);shift=np.arange(-scale,scale+1)
    anchors=[];query=[]
    for k,a in enumerate(x):
        if (k==1 and mode=='ct') or (k==0 and mode=='m7'):continue
        A=a[rim][:,18+shift[:,None]+r]
        B=a[m][:,18+r]
        def feature(z):
            g=z-z.mean(axis=-1,keepdims=True)
            g=g/np.sqrt(np.mean(g*g,axis=-1,keepdims=True)+(6 if k==0 else 18)**2)
            return g/np.sqrt(2*radius+1)
        anchors.append(feature(A));query.append(feature(B))
    return np.concatenate(anchors,axis=-1),np.concatenate(query,axis=-1),-shift
def ridge(a,b,d,width=2.,reg=.01):
    w=np.exp(-.5*(d/width)**2);w/=w.sum()*len(a)
    mean=(a*w[None,:,None]).sum((0,1))
    x=(a-mean).reshape(-1,len(mean));wt=np.tile(w,len(a));q=np.tile(d,len(a))
    beta=np.linalg.solve(x.T@(wt[:,None]*x)+reg*np.eye(len(mean)),x.T@(wt*q))
    return (b-mean)@beta
def kernel(a,b,d,width=2.,rate=4.,spatial=None):
    z=cdist(b,a.reshape(-1,a.shape[-1]),'sqeuclidean').reshape(len(b),len(a),len(d))
    energy=-rate*z-.5*(d/width)**2
    if spatial is not None:energy+=spatial[...,None]
    w=np.exp(energy-energy.max((1,2),keepdims=True)).sum(1)
    return (w@d)/w.sum(1)
def neighbors(v,m,radius=5.):
    return -1.5*np.log1p(cdist(np.argwhere(m),np.argwhere(v&~m),'sqeuclidean')/radius**2)
def nearest(x,v,m,radius=8,scale=8,mode='both',width=2.,rate=4.,spatial=True):
    a,b,d=bank(x,v,m,radius,scale,mode)
    return kernel(a,b,d,width,rate,neighbors(v,m) if spatial else None)
def spatial_ridge(a,b,d,spatial,width=2.,reg=.01):
    # Precompute empirical moments for each anchor, then fit with geometry-dependent local weights.
    w=np.exp(-.5*(d/width)**2);w/=w.sum()
    g=np.exp(spatial);g/=g.sum(1,keepdims=True)
    N=a.shape[-1];mu=g@(a*w[None,:,None]).sum(1)
    e=a.swapaxes(1,2)@(a*w[None,:,None])
    B=(g@e.reshape(len(a),-1)).reshape(len(g),N,N)-mu[:,:,None]*mu[:,None,:]
    c=g@(a*(w*d)[None,:,None]).sum(1)
    fit=np.linalg.solve(B+reg*np.eye(N),c[...,None])[...,0]
    return ((b-mu)*fit).sum(-1)
