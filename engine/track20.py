"""Cross-check a native CT flow with a registered surface response, using observed knots as fixed anchors."""
import numpy as np
from scipy import ndimage as nd
import irregular19 as irr, mend, transport18 as tr
from facefit import norm,dot

def sample(g,m,field):
    p,n=tr.coordinates(g)
    active=mend.dense(m.astype(float)[...,None],tr.SCALE)[...,0]>1.e-9
    v,ok=field.sample(p[...,None,:]+n[...,None,:]*np.arange(-48,49)[:,None])
    if not ok.all() or not np.isfinite(v).all():raise ValueError('Incomplete strips')
    if not v.any():raise ValueError('No signal')
    return active,v

def flows(v,active):
    solve=irr.integrate(active)
    return np.array([irr.follow(v,w,s,solve) for w,s in [(8,.50),(5,.45)]])

def knot(h,m):
    out=np.zeros(m.shape)
    out[1:-1,1:-1]=h[::tr.SCALE,::tr.SCALE]
    out[~m]=0
    return out

def mix(c,s,b):
    # Finer native flow, smoother native flow with double weight, and a wide spatial
    # window on the registered response. Locally rough motion has weaker support.
    x=(c+2*s+b)*.25
    diff=x-nd.gaussian_filter(x,1.5)
    rough=nd.gaussian_filter(diff*diff,2.)**.5
    return x*np.clip(1.10-.28*rough,.2,1.)

def measurements(g,m,ct,detector):
    active,raw=sample(g,m,ct)
    if (raw.max(-1)<=0).any():raise ValueError('Empty CT profile')
    _,prob=sample(g,m,detector)
    if np.any(np.asarray(ct.shape)!=np.asarray(detector.shape)):raise ValueError('Native volumes must be registered')
    solve=irr.integrate(active)
    fine=flows(raw,active)
    smooth=irr.follow(raw,7,1.,solve)
    response=irr.follow(prob,7,1.5,solve)
    return raw,prob,fine,smooth,response

def feature_matrix(g,m,p,raw,prob,fine,s,b):
    # No chart IDs or coordinates. Features are computed solely from information available during repair.
    c=fine.mean(0)
    def local(h,sigma=2.5):return knot(nd.gaussian_filter(h,sigma),m)
    def band(v,h,w):
        return tr.lookup(v,48+h[...,None]+np.arange(-w,w+1)).mean(-1)
    z=mend.dense(dot(p-g,mend.normals(g))[...,None],5)[...,0]
    at=band(prob,z,2)/255
    outer=.5*(band(prob,z-8,3)+band(prob,z+8,3))/255
    contrast=(band(raw,z,2)-.5*(band(raw,z-7,2)+band(raw,z+7,2)))/15
    curvature=sum(np.sum(t*t,-1) for t in np.gradient(mend.normals(g),axis=(0,1)))**.5
    change=norm(p-g)
    motion=mix(c,s,b)
    rough=np.abs(motion-nd.gaussian_filter(motion,2))
    conf=local(at)
    return np.stack([nd.distance_transform_edt(m),curvature,nd.gaussian_filter(curvature,1.6),
      change,nd.gaussian_filter(change,1.),local(abs(c-b)),local(abs(s-c)),local(abs(fine[0]-fine[1])),
      local(rough),local(np.hypot(*np.gradient(motion))),local(abs(motion-z)),conf,
      local(outer),local(contrast),local(abs(contrast)),local(at,6),local(abs(s-b),6),
      local(abs(motion-z),6),local(np.maximum(0,outer-at)),change*(1-conf)],-1)[m]

def predict(g,m,data,ablate=True):
    raw,prob,fine,s,b=data
    c=fine.mean(0)
    vals={'fusion':(mix(c,s,b),.065)}
    if ablate:vals.update(round19=(c,.05),native=(mix(c,s,s),.065),detector=(b,.065))
    sols={};logs={}
    for k,(h,sp) in vals.items():
        q=irr.relaxed(g,m,knot(h,m),sp,.05)
        sols[k],logs[k]=irr.finish(g,m,q)
        if tr.alignment(g,sols[k])<.2:raise ValueError('Inverted cell')
    X=feature_matrix(g,m,sols['fusion'],*data)
    return sols,logs,X

def risk(X,model):
    from scipy.special import expit
    mu,sigma,w=(np.asarray(model[k]) for k in ['mu','sigma','w'])
    if not (np.isfinite(X).all() and np.all(sigma>0) and X.shape[1]==len(w)-1 and np.isfinite(w).all()):raise ValueError('Risk inputs')
    return expit(np.clip((X-mu)/sigma,-5,5)@w[1:]+w[0])

def review_score(X,model):
    # The score ranks points for inspection. The explicit rule is a warning, not a probability estimate.
    guard=((X[:,5]>3.)&(X[:,11]<.12))|(X[:,5]>6.)
    return np.maximum(risk(X,model),guard*.50)
