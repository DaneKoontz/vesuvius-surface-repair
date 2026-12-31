"""Experimental normal-displacement ranker. Does not consume hidden chart coordinates."""
import numpy as np
from scipy import ndimage as ndi
import mend
Z=np.arange(-20,21,2,dtype='f4')
DENSE=np.arange(-20,21,dtype='f4')
S=np.s_[2:-2,2:-2]
def dot(a,b):return (a*b).sum(-1)
def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a)[...,None],1.e-9)
def inward(plate,shape):
    n=mend.normals(plate)
    center=.5*(np.array(shape)[::-1]-1)
    r=center-plate;r[...,2]=0.
    cos=dot(n,unit(r));sign=-1 if np.median(cos[S])<0 else 1
    return n*sign,cos*sign
def profile(plate,normal,read_ct):
    # Mean and spread across 3 by 3 points on each local tangent plane.
    n=normal[S];p=plate[S]
    u=unit(np.cross(n,np.gradient(plate,axis=0)[S]));v=np.cross(n,u)
    q=p[...,None,:]+n[...,None,:]*np.arange(-25,26)[:,None]
    values=[]
    for a,b in np.ndindex(3,3):
        t=q+2*((a-1)*u+(b-1)*v)[...,None,:]
        values.append(read_ct(t))
    return np.mean(values,axis=0),np.std(values,axis=0)
def features(plate,paths,shape,rim_support,m7,read_ct):
    """Return feature cube, count before CT, oriented normals and CT profiles for diagnostics."""
    n,orient=inward(plate,shape)
    h,w=plate[S].shape[:2];z=np.broadcast_to(Z,(h,w,len(Z)))
    shift=dot(paths-plate,n);delta=z-shift[S][...,None]
    y,x=np.indices((h,w))
    rim=np.minimum.reduce([y+1,x+1,h-y,w-x])
    q=plate[S][...,None,:]+n[S][...,None,:]*DENSE[:,None]
    line,ok=m7(q)
    if not ok.all():raise ValueError('Incomplete M7 coverage')
    line=ndi.gaussian_filter1d(line.astype('f4')/255,.8,axis=-1)
    def level(x):return x[...,None]
    fields=[z,abs(z),delta,abs(delta),level(shift[S]),level(rim),level(orient[S]),rim_support,
            level(ndi.gaussian_filter(shift,1)[S]),level(ndi.laplace(shift)[S]),
            level(norm(np.stack(np.gradient(shift),axis=-1))[S])]
    def along(line,r,off):
        return line[...,np.clip(r+Z.astype(int)+off,0,2*r)]
    fields.extend([along(line,20,j) for j in [-6,-3,0,3,6]])
    fields.extend([level(line.max(-1)),level(line.mean(-1)),level(line[...,20]),
                   level(DENSE[np.argmax(line-.002*DENSE**2,axis=-1)])])
    nbase=len(fields)
    a,b=profile(plate,n,read_ct)
    local=ndi.gaussian_filter1d(a,.9,axis=-1)
    standardized=(local-local.mean(-1,keepdims=True))/np.maximum(local.std(-1,keepdims=True),2)
    for v in [local,standardized,b]:
        fields.extend([along(v,25,j) for j in [-5,-2,0,2,5]])
        fields.extend([along(v,25,-j)-along(v,25,j) for j in [1,3,5]])
    fields.extend([level(a.mean(-1)),level(a.std(-1))])
    X=np.stack(np.broadcast_arrays(*fields),-1).astype('f4')
    if not np.isfinite(X).all():raise ValueError('Non-finite features')
    return X,nbase,n,a,b
def targets(plate,n,ref,sel):
    d=ref[S]-plate[S]
    return (norm(d[...,None,:]-Z[:,None]*n[S][...,None,:])<=4)[sel[S]]
def fit(x,y,weights):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=.09,max_iter=95,max_leaf_nodes=15,max_depth=5,
           min_samples_leaf=160,l2_regularization=4.,max_bins=80,early_stopping=False,random_state=11).fit(x,y,sample_weight=weights)
def estimate(model,X,plate,n):
    """Prefer the strongest mode, with light smoothing in space and depth."""
    p=model.predict_proba(X.reshape(-1,X.shape[-1]))[:,1].reshape(X.shape[:-1])
    p=ndi.gaussian_filter(p,(.55,.55,.55))
    ix=p.argmax(-1)
    delta=Z[ix]
    # Local parabolic interpolation of the winning depth bin. No global mean across wraps.
    center=np.take_along_axis(p,ix[...,None],-1)[...,0]
    l=np.take_along_axis(p,np.maximum(ix-1,0)[...,None],-1)[...,0]
    r=np.take_along_axis(p,np.minimum(ix+1,len(Z)-1)[...,None],-1)[...,0]
    delta=delta+np.where((ix==0)|(ix==len(Z)-1),0,(r-l)/np.maximum(2*center-l-r,1.e-6))
    pred=plate.copy();pred[S]+=n[S]*delta[...,None]
    return pred,center
