"""Experimental independent rim-to-rim consistency check in native CT. No brightness snapping or reference in tracking."""
import numpy as np
from scipy.ndimage import gaussian_filter
from facefit import norm,unit
import mend
STEPS=10
DEPTHTRACE=np.arange(-32,33)
def segments(m):
    ids=np.arange(m.size).reshape(m.shape)
    for ax in [0,1]:
        for g,idx in zip(m.swapaxes(0,ax),ids.swapaxes(0,ax)):
            limits=np.flatnonzero(np.diff(np.r_[False,g,False].astype(int)))
            for i,j in limits.reshape(-1,2):
                if not 0<i<j<len(g):raise ValueError('Need two endpoints')
                yield ax,idx[i-1:j+1]
def strips(p,m,ct):
    # Place the chart on coordinates for sampling. No depth shift is favored after leaving the first anchor.
    ns=mend.normals(p).reshape(-1,3);r=p.reshape(-1,3)
    coords=[];labels=[];edges=[]
    for ax,idx in segments(m):
        d=np.arange((len(idx)-1)*STEPS+1)
        k=(d//STEPS).clip(0,len(idx)-2);w=(d/STEPS-k)[:,None]
        def interp(a):return a[idx[k]]*(1-w)+a[idx[k+1]]*w
        xyz=interp(r);n=unit(interp(ns))
        coords.append(xyz[:,None,:]+n[:,None,:]*DEPTHTRACE[:,None])
        labels.append((ax,idx));edges.append(len(xyz))
    scan,ok=ct.sample(np.vstack(coords))
    if not ok.all() or np.any(scan.max(1)<=0):raise ValueError('Incomplete CT trace')
    return [(ax,idx,x) for (ax,idx),x in zip(labels,np.split(scan,np.cumsum(edges)[:-1]))]
def trace(p,m,ct,width=7):
    """Follow adjacent profiles using subvoxel correlation and two independent one-way starts per run."""
    runs=strips(p,m,ct);h=max(len(a) for _,_,a in runs);L=len(runs)*2
    data=np.zeros((L,h,len(DEPTHTRACE)),float)
    for j,(_,_,x) in enumerate(runs):
        v=gaussian_filter(x.astype(float),(.65,.85),mode='nearest')
        data[2*j,:len(x)]=v;data[2*j+1,:len(x)]=v[::-1]
    shifts=np.arange(-3,4);c=np.arange(-width,width+1)
    w=np.exp(-.5*(c/(.78*width))**2);w/=w.sum()
    path=np.zeros((L,h));rho=path.copy();index=np.arange(L)
    # Estimate signed depth drift. Bright and dark bands have equal standing in the match.
    for j in range(h-1):
        base=32+path[:,j]
        centers=np.floor(base).astype(int);f=base-centers
        u=centers[:,None]+c
        a=data[index[:,None],j,u]*(1-f[:,None])+data[index[:,None],j,u+1]*f[:,None]
        z=u[:,None,:]+shifts[:,None]
        b=data[index[:,None,None],j+1,z]*(1-f[:,None,None])+data[index[:,None,None],j+1,z+1]*f[:,None,None]
        a-=(a@w)[:,None];b-=(b@w)[:,:,None]
        corr=((a*w)[:,None,:]*b).sum(-1)/np.sqrt(((a*a)@w+2.)[:,None]*((b*b)@w+2.))
        quality=corr-.012*shifts**2
        peak=np.argmax(quality,axis=1)
        i=peak.clip(1,len(shifts)-2);x,y,z=[quality[index,i+k] for k in (-1,0,1)]
        refine=np.clip(.5*(z-x)/np.maximum(2*y-x-z,1.e-8),-.5,.5)
        delta=shifts[peak]+refine*(peak==i)
        path[:,j+1]=np.clip(path[:,j]+delta,-19.,19.);rho[:,j+1]=corr[index,peak]
    positions=np.full((m.size,4),np.nan);closure=[];match=[];tracks=[]
    for j,(ax,idx,x) in enumerate(runs):
        a=path[2*j,:len(x)];b=path[2*j+1,:len(x)][::-1]
        closure.extend([a[-1],b[0]]);match.extend(rho[2*j:2*j+2,1:len(x)].ravel())
        positions[idx[1:-1],2*ax]=a[STEPS:-1:STEPS]
        positions[idx[1:-1],2*ax+1]=b[STEPS:-1:STEPS]
        tracks.append((ax,idx,x,a,b))
    result=positions[m.ravel()]
    if not np.isfinite(result).all():raise ValueError('Trace coverage')
    return result,np.asarray(closure),np.array(match),tracks
def report(paths,closure,match,tol=4.):
    center=np.median(paths,axis=1);rng=np.ptp(paths,axis=1)
    return dict(points=len(center),ends=len(closure),join4=int((abs(closure)<=tol).sum()),
        med_closure=float(np.median(abs(closure))),med_range=float(np.median(rng)),med_center=float(np.median(center)),
        med_abs=float(np.median(abs(center))),med_match=float(np.median(match)),
        near4=int((abs(center)<=tol).sum()),all4=int((abs(paths).max(1)<=tol).sum()),
        below=int((np.max(paths,axis=1)<-tol).sum()),above=int((np.min(paths,axis=1)>tol).sum()),
        limit=int((abs(paths).max(1)>=19).sum()))
