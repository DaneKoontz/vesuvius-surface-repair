"""Normal shifts from local profiles. All features are computed relative to the patch's own observed knots."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from facefit import norm,dot,unit
from precision23 import indexed
import mend,profile22
def smooth(x,m,r):
    out=np.zeros((*m.shape,*x.shape[1:]))
    out[m]=x
    den=nd.gaussian_filter(m.astype(float),r)[m]
    return nd.gaussian_filter(out,(r,r)+tuple([0]*(x.ndim-1)))[m]/den.reshape((-1,)+(1,)*(x.ndim-1))
def data(b,q,prior):
    m=b['mask'];n=m.sum();x,v=b['profiles'],b['valid'];g=b['bending']
    keep=(~m)&v
    N=mend.normals(q);a=N[m]
    S,W=indexed(x,v,m)
    h=np.arange(-8,9,dtype=float)
    def anchored(f):return f[:n]-W@f[n:]
    def posterior(f,temp=.15,width=3.):return softmax(f/temp-.5*(h/width)**2,axis=1)@h
    raw=[];unc=[];votes=[]
    for i,F in enumerate([S.mean(0),*S]):
        z=posterior(F);l=posterior(F,.1,5)
        r=anchored(z);votes.extend([z[:n],r,anchored(l),posterior(F,.22,2.)[:n]])
        if i==0:
            conf=F[:n].max(1)
            var=np.sqrt(np.maximum(0,W@(z[n:]**2)-(W@z[n:])**2))
    for i,X in enumerate(x):
        f=np.r_[X[m],X[keep]]
        amp=nd.gaussian_filter1d(f,1.,axis=1)
        floor=[5.,17.][i]
        for span in (3,6,11):
            segment=amp[:,18-span:19+span];d=segment.std(1)+floor
            odd=(segment-segment[:,::-1])[:,span+1:]
            y=odd.mean(1)/d
            raw.extend([y[:n],anchored(y)])
            z=(np.maximum(0,segment-segment.min(-1,keepdims=True))@np.arange(-span,span+1))/((segment-segment.min(-1,keepdims=True)).sum(1)+floor*span)
            raw.append(anchored(z))
            if i==1:
                local=softmax((segment-segment.mean(1,keepdims=True))/55.,axis=1)@np.arange(-span,span+1)
                votes.extend([local[:n],anchored(local)])
        for k in (1,2,4,6,8):
            offset=(amp[:,18+k]-amp[:,18-k])/d
            raw.append(anchored(offset))
        unc.extend([d[:n],amp[:n,18],amp[:n,13:24].max(1)-amp[:n,18]])
    disp=np.column_stack([dot((b[k]-q)[m],a) for k in ['bending','fusion','native','detector','round19']])
    delta=dot((prior-q)[m],a)
    lap=sum(np.gradient(np.gradient(q,axis=k),axis=k) for k in (0,1))
    curv=dot(lap[m],a)
    sharp=dot((nd.laplace(q,axes=(0,1)) if False else np.stack([nd.laplace(q[...,k]) for k in range(3)],-1))[m],a)
    turn=np.sqrt(sum(norm(y)**2 for y in np.gradient(N,axis=(0,1))))[m]
    geom=np.column_stack([delta,disp,curv,sharp,sharp-curv])
    src=np.column_stack(votes);pix=np.column_stack(raw)
    z=np.column_stack([src,pix])
    gates=np.column_stack([np.clip((turn-.1)/.12,-1,1),np.clip((conf-.5)/.35,-1,1),np.clip((var-1.)/1.,-1,1),np.clip((b['risk']-.25)*3,-1,1),
               np.clip(nd.distance_transform_edt(m)[m]/2.-1,-1,1),np.clip((unc[4]-100.)/100.,-1,1)])
    return dict(src=src,pix=pix,geom=geom,gates=gates,raw=S,W=W,bias=delta,prior=prior[m]-q[m],normals=a)
def features(d,m,family):
    a,c,g,u=d['src'],d['pix'],d['geom'],d['gates']
    if family=='template':return np.column_stack([a,smooth(a,m,.9),g[:,:1]])
    if family=='wave':return np.column_stack([a,c,smooth(np.c_[a,c],m,.9),g[:,:1]])
    if family=='smooth':return np.column_stack([a,c,g,smooth(np.c_[a,c,g],m,.85),smooth(np.c_[a,g],m,2.)])
    key=np.column_stack([a[:,[0,1,2,5,9,14,17]],c[:,[1,7,15,21]],g[:,[0,1,2,6,7]]])
    f=np.column_stack([a,c,g,smooth(key,m,.9),smooth(key,m,2.)])
    if family=='gated':return np.c_[f,(u[:,:,None]*key[:,None,:]).reshape(len(a),-1)]
    raise ValueError(family)
def fit(x,y,w,penalty=.1,robust=1.):
    # Smooth L1 objective with Gaussian coefficient shrinkage. Odd features give zero shift for zero cue.
    w=w/w.sum()
    scale=np.sqrt(w@(x*x)).clip(.01);M=np.clip(x/scale,-4,4)
    beta=np.zeros(x.shape[1]);eye=np.eye(x.shape[1])
    for _ in range(14):
        a=w/np.hypot(1.,(M@beta-y)/robust)
        B=M.T*a
        n=np.linalg.solve(B@M+penalty*eye,B@y)
        if np.linalg.norm(beta-n)<1e-7:break
        beta=n
    return dict(scale=scale.tolist(),coef=beta.tolist(),penalty=penalty,robust=robust)
def estimate(x,model):
    return np.clip(x/model['scale'],-4,4)@model['coef']
def extended(b,d):
    """Alternate, wider capture range. Contrast displacement is calibrated by nearby fixed points."""
    x,v,m=b['profiles'],b['valid'],b['mask'];W=d['W'];n=int(m.sum())
    h=np.arange(-13,14);o=np.arange(-5,6);f=np.exp(-.5*(o/3.2)**2);f/=f.sum()
    X=[];gates=[];Q=[]
    ii=np.argwhere(~m&v);jj=np.argwhere(m);w=(1+cdist(np.vstack([jj,ii]),ii,'sqeuclidean')/25)**-1.5
    np.fill_diagonal(w[n:],0);w/=w.sum(1,keepdims=True)
    for k,a in enumerate(x):
        r=np.r_[a[m],a[~m&v]];p=r[:,18+h[:,None]+o];t=(w@r[n:])[:,18+o]
        p=p-(p@f)[...,None];t=t-(t@f)[:,None];floor=[3.,11.][k]
        den=lambda a:np.sqrt((a*a)@f+floor*floor)
        Q.append((p*(t*f)[:,None,:]).sum(-1)/(den(p)*den(t)[:,None]))
    for j,a in enumerate([.5*(Q[0]+Q[1]),*Q]):
        z=softmax(a/.12-.5*(h/6.)**2,axis=1)@h
        X.extend([z[:n],z[:n]-W@z[n:]])
        v0=a[:n];gates.append(np.clip((v0.max(1)-v0[:,13]-.18)*4,-1,1))
        for rad in (1.2,2.2):
            vote=softmax(smooth(v0,m,rad)/.085-.5*(h/6.)**2,axis=1)@h
            X.extend([vote,vote-W@z[n:]])
    g=d['geom'];base=d['src'];k=np.column_stack([base[:,[0,1,2,5,9,14,17]],g[:,[0,1,2,6,7]],np.array(X)[[0,1,2,4,6,12]].T])
    u=np.c_[d['gates'],np.column_stack(gates)]
    return np.c_[base,d['pix'],g,np.array(X).T,smooth(k,m,.9),smooth(k,m,2.),(u[:,:,None]*k[:,None,:]).reshape(len(k),-1)]
def orient(d,m):
    """Separate gate interactions for a single geometric cue or a single channel."""
    g=d['geom'];a=d['src']
    k=np.c_[a[:,[0,1,2,5,9,14,17]],g[:,[0,1,2,6,7]],d['pix'][:,[1,7,15,21]]]
    sg=smooth(k,m,1.2)
    return np.column_stack([k,sg,smooth(k,m,2.),(d['gates'][:,:,None]*k[:,None,:]).reshape(len(a),-1)])
