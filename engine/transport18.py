"""Estimate surface position by transporting native CT intensity between adjacent profiles.

All routines below use the two intact rings, the interpolated seed and native voxels only.
Coordinates use XYZ in native voxel units. No evaluation masks or chart identifiers.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.fft import dstn,idstn
import facefit,mend,sheetfit,slide16
from facefit import S,dot,norm,unit
SCALE=5
WINDOW=80
Z=np.arange(-18,19,dtype=float)

def coordinates(g):
    return mend.dense(g,SCALE),unit(mend.dense(mend.normals(g),SCALE))

def bounds(g):
    p,n=coordinates(g)
    return np.concatenate([q.reshape(-1,3) for q in (p-WINDOW*n,p+WINDOW*n,g-6,g+6)])

def strips(g,ct):
    p,n=coordinates(g);rows=[]
    for start in range(0,len(p),10):
        sl=slice(start,start+10)
        a,ok=ct.sample(p[sl,...,None,:]+n[sl,...,None,:]*np.arange(-WINDOW,WINDOW+1)[:,None])
        if not ok.all():raise ValueError('Missing native CT strips')
        rows.append(a)
    return np.concatenate(rows)

def integrate(dy,dx):
    """Least squares integration of edge slopes with the perimeter clamped to zero."""
    m=dy.shape[0]
    if dy.shape!=(m,m+1) or dx.shape!=(m+1,m):raise ValueError('Need square grid edge arrays')
    spec=2-2*np.cos(np.arange(1,m)*np.pi/m)
    rhs=(dy[:-1]-dy[1:])[:,1:-1]+(dx[:,:-1]-dx[:,1:])[1:-1,:]
    return np.pad(idstn(dstn(rhs,type=1)/(spec[:,None]+spec[None,:]),type=1),1)

def lookup(x,z):
    u=z.clip(0,x.shape[-1]-1.001);a=u.astype('i4');w=(u-a).astype('f4')
    def take(k):return np.take_along_axis(x,k,axis=-1)
    return take(a)*(1-w)+take(a+1)*w

def follow(x,width,avg,steps=15,reg=1.):
    """Refit the depth at each position by aligning profiles with both neighbors.

    A local linear brightness-constancy step gives one residual displacement per edge.
    Solve for one shared surface after each step, allowing nonintegrable edges to disagree.
    """
    x=nd.gaussian_filter(x,(avg,avg,.9))
    u=np.arange(-width*2,width*2+1)
    weights=np.exp(-.5*(u/width)**2).astype('f4');weights/=weights.sum()
    h=np.zeros(x.shape[:2])
    for _ in range(steps):
        f=lookup(x,(x.shape[-1]//2)+h[...,None]+u)
        dz=np.gradient(f,axis=-1);slopes=[]
        for k in (0,1):
            v=f.swapaxes(0,k);w=dz.swapaxes(0,k)
            grad=(w[1:]+w[:-1])/2
            dd=-((grad*(v[1:]-v[:-1]))@weights)/((grad*grad)@weights+reg)
            slopes.append((np.diff(h,axis=k)+dd.swapaxes(0,k)).clip(-5.,5.))
        h=.2*h+.8*integrate(*slopes)
    return h

def track(g,data):
    if data.shape!=(111,111,161) or not np.isfinite(data).all():raise ValueError('Invalid CT volume')
    a=follow(data,8,.50);b=follow(data,5,.45)
    def at_knots(h):return h[SCALE:-SCALE:SCALE,SCALE:-SCALE:SCALE]
    h=at_knots((a+b)/2)
    info=dict(peak_flow=float(np.max(abs(h))),scale_gap=float(np.mean(abs(a-b))),
              scale_gap95=float(np.percentile(abs(a-b),95)),edge_fraction=float((abs(a)>64).mean()))
    # Reduce small integrated drifts. Preserve deep bends when the patch has coherent relief.
    rms=np.sqrt(np.mean(h*h));factor=1.-.25*min(1.,(5./max(1.e-9,rms))**2)
    info['retained']=float(factor)
    h=np.clip(h*factor,-60.,60.)
    q=g.copy();q[S]+=h[...,None]*mend.normals(g)[S]
    fit={}
    p=slide16.regional(q,np.full_like(h,.65),1.,4.,1.2,.05,.05,.25,budget=1600,details=fit)
    if not np.isfinite(p).all() or fit['cost']>fit['initial_cost']+1.e-6:raise ValueError('Sheet optimization failed')
    info['fit']=fit
    return p,h,info

def profiles(p,ct):
    n=mend.normals(p)
    def read(x):
        a,ok=ct.sample(x)
        if not ok.all():raise ValueError('Incomplete local profile')
        return a
    f=read(p[S][...,None,:]+n[S][...,None,:]*np.arange(-25,26)[:,None])
    mu,sd=facefit.profile(p,n,read)
    return dict(field=f,mu=mu,sd=sd)

def features(v):
    # Local signed gradient and strength relative to other possible edges.
    f=v['field'];a=v['mu'];sd=v['sd'];ix=(Z+25).astype(int)
    z=np.broadcast_to(Z,f.shape[:2]+Z.shape)
    feats=[z,abs(z-2.5)]
    for src in (f,a):
        for sigma in (.9,1.8,3.):
            g=-nd.gaussian_filter1d(src,sigma,order=1,axis=-1)[...,ix]
            high=g.max(-1,keepdims=True)
            feats.extend([g,g-high,g/np.maximum(high,1.),nd.gaussian_filter(g,(.85,.85,.65))])
        smooth=nd.gaussian_filter1d(src,1.,axis=-1)
        med=np.median(smooth,-1,keepdims=True)
        for j in (-5,-3,-1,0,1,3,5):feats.append(smooth[...,ix+j]-med)
    feats.extend([sd[...,ix+j] for j in (-3,0,3)])
    y,x=np.indices(f.shape[:2])
    feats.extend([np.minimum.reduce([y+1,x+1,len(y)-y,len(y)-x])[...,None],f[...,ix]-a[...,ix],a[...,ix]])
    X=np.stack(np.broadcast_arrays(*feats),-1).astype('f4')
    if X.shape!=(21,21,37,46) or not np.isfinite(X).all():raise ValueError('Profile features')
    return X

def normals4(p):
    # Check both triangulations of every cell touching the hole, including the seam.
    q=p[1:-1,1:-1]
    a,b,c,d=q[:-1,:-1],q[1:,:-1],q[:-1,1:],q[1:,1:]
    return np.stack([np.cross(b-a,c-a),np.cross(c-d,b-d),np.cross(b-a,d-a),np.cross(d-a,c-a)])

def alignment(g,p):
    a,b=normals4(g),normals4(p)
    if np.min(norm(a))<1.e-5:raise ValueError('Degenerate starting cell')
    return float(dot(unit(a),unit(b)).min())

def protect(g,proposal):
    if not np.isfinite(proposal).all():raise ValueError('Nonfinite proposal')
    for k in (1.,.75,.5,.25,0.):
        q=proposal.copy() if k==1. else g+k*(proposal-g)
        if (q>0).all() and alignment(g,q)>=.20:return q,k
    raise ValueError('Folded starting sheet')

def score(model,X):
    if model.training.get('variant')!='transport18' or X.shape[-1]!=model.n_features_in_:
        raise ValueError('Wrong edge model')
    return model.predict_proba(X.reshape(-1,46))[:,1].reshape(X.shape[:-1])

def mode(s):
    ix=s.argmax(-1)
    def take(i):return np.take_along_axis(s,i.clip(0,len(Z)-1)[...,None],-1)[...,0]
    c=take(ix);l=take(ix-1);r=take(ix+1)
    sub=.5*(r-l)/np.maximum(2*c-r-l,1.e-6)
    return Z[ix]+np.where((ix==0)|(ix==len(Z)-1),0.,np.clip(sub,-.5,.5))

def decision(s,penalty=1.):
    if s.shape!=(21,21,37) or not np.isfinite(s).all():raise ValueError('Bad scores')
    z=np.abs(Z[:,None]-Z[None,:])
    a=nd.gaussian_filter(s,(.35,.35,.55))
    utility=(z<=3.).astype(float)-penalty*(z>11.)
    dz=mode(a@utility)
    # Fraction of local support near this decision. A rank for review, not calibrated confidence.
    support=np.sum(a*(abs(Z-dz[...,None])<=4.),axis=-1)/np.maximum(a.sum(-1),1.e-9)
    return dz,support

def place(g,p,s,penalty=1.):
    dz,support=decision(s,penalty)
    q=p.copy();q[S]+=mend.normals(p)[S]*dz[...,None]
    result,k=protect(g,q)
    return result,support,k

def substrate(g,ct):
    p,h,info=track(g,strips(g,ct))
    p,info['flow_scale']=protect(g,p)
    return p,h,info

def execute(g,ct,model):
    p,h,info=substrate(g,ct)
    X=features(profiles(p,ct))
    s=score(model,X)
    q,support,k=place(g,p,s)
    info.update(edge_scale=k,min_alignment=alignment(g,q),support_mean=float(support.mean()),
                low_support=int((support<.65).sum()))
    return dict(track=p,proposal=q,h=h,scores=s,support=support,info=info)
