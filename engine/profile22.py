"""Local normal profiles and self-calibration from each chart's surviving points only."""
from scipy.spatial.distance import cdist
from scipy import ndimage as nd
import numpy as np
from facefit import dot,norm,unit
import mend
Z=np.arange(-18,19)
def scanlines(p,m,volumes):
    normal=mend.normals(p)
    # Approximate the local tangent plane over a disk considerably smaller than a lattice step.
    r=unit(np.gradient(p,axis=0));c=unit(np.cross(normal,r))
    d=np.array([(i,j) for i in range(-2,3) for j in range(-2,3) if i*i+j*j<=5])*2.
    f=p[:,:,None,:]+r[:,:,None,:]*d[:,0,None]+c[:,:,None,:]*d[:,1,None]
    xyz=f[:,:,:,None,:]+normal[:,:,None,None,:]*Z[:,None]
    rows=[];use=np.ones(m.shape,dtype=bool)
    for v in volumes:
        values,ok=v.sample(xyz)
        use &= ok.all(axis=(2,3))
        rows.append(values.mean(2,dtype=float))
    return np.stack(rows),use
def features(x,valid,m,radius=5.,width=5.):
    # Use only observed, intact anchors as templates even during calibration.
    obs=valid&~m
    if obs.sum()<8:raise ValueError('No rim')
    loc=np.argwhere(m);D=cdist(loc,np.argwhere(obs),'sqeuclidean')
    W=(1+D/radius**2)**-1.5;W/=W.sum(1)[:,None]
    u=np.arange(-9,10);shift=np.arange(-8,9)
    wind=np.exp(-.5*(u/width)**2);wind/=wind.sum()
    def center(y):
        t=y-(y@wind)[...,None]
        v=np.sqrt((t*t)@wind)
        return t,v
    ans=[]
    for i,a in enumerate(x):
        t=W@a[obs]
        ke,st=center(t[:,u+18]);q,sd=center(a[m][:,18+shift[:,None]+u])
        floor=[4.,15.][i]
        cov=(q*(ke*wind)[:,None,:]).sum(-1)
        comp=cov/(np.hypot(st[:,None],floor)*np.hypot(sd,floor))
        comp[~valid[m]]=0
        ans.append((comp,st,sd))
    return ans
def posterior(sim,tau=.14,sigma=3):
    h=np.arange(-8,9)
    w=np.exp(sim/tau-.5*(h/sigma)**2)
    return (w@h)/w.sum(-1)
def smooth(v,m,rad=.6):
    a=m.astype(float);z=np.zeros_like(a);z[m]=v
    return nd.gaussian_filter(z,rad)[m]/nd.gaussian_filter(a,rad)[m]
