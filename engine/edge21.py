"""Use the visible shoulders of an irregular gap to estimate how much to move along two axes."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.distance import cdist
from facefit import norm,dot
from basis21 import axes
import mend,irregular19 as irr,transport18 as tr
CAND=('bending','native','fusion')
def errors(b):
    e=b['edge'];g=b['bending']
    return {k:float(norm((b['edge_'+k]-g)[e]).mean()) if e.any() else 0. for k in CAND}
def choose(b):
    er=errors(b)
    if not b['edge'].any():return 'fusion'
    return min(CAND,key=lambda k:er[k])
def field(b,k='fusion',scale=4.,prior=0.5):
    """Shrink least squares scales for the normal and tangential displacements.
    Each knot borrows held-edge evidence with a radial kernel; the observation precision
    is proportional to squared proposed movement. Near-zero motion carries little evidence.
    """
    g=b['bending'];m=b['mask'];e=b['edge']
    a=b['edge_bending'];p=b['edge_'+k]
    ndx,tdx=axes(g,b[k]);an,at=axes(a,p)
    w=cdist(np.argwhere(m),np.argwhere(e),'sqeuclidean')
    if scale==0:w=np.ones_like(w)
    else:w=(1+w/(scale*scale))**-1.5
    w=w/np.maximum(w.sum(-1,keepdims=True),1.e-12)
    def weight(x,center):
        return (w@dot(g[e]-a[e],x[e])+prior*center)/(w@dot(x[e],x[e])+prior)
    return ndx[m],tdx[m],weight(an,1.),weight(at,.35)
def adapt(b,scale=4.,prior=.5,k='fusion',fixedtan=False,limit=1.10):
    m=b['mask'];g=b['bending']
    n,t,a,c=field(b,k,scale,prior)
    if fixedtan:c=c*0+.35
    p=g.copy()
    p[m]+=n*a.clip(0,limit)[:,None]+t*c.clip(0,1.)[:,None]
    return p
def trial(b):
    m=b['mask'];g=b['bending']
    out={k:b[k] for k in CAND}
    out['edge_pick']=b[choose(b)]
    for k in ['fusion','native']:
        n,t=axes(g,b[k])
        out['reduce_'+k]=g+n+.35*t
    for scale in [0,2.,5.]:
        for prior in [.1,.5,2.]:
            out['a%.0f_p%.1f'%(scale,prior)]=adapt(b,scale,prior)
    out['tangent']=adapt(b,5,.5,fixedtan=True)
    out['alternate']=adapt(b,5,.5,'native')
    return out

def component(b,native=False):
    """Choose the scan source, then calibrate against an independently re-fitted shoulder."""
    g,m,e=b['bending'],b['mask'],b['edge']
    if int(e.sum())<8:raise ValueError('Insufficient visible shoulder')
    means=errors(b)
    k='native' if native or means['native']<.95*means['fusion'] else 'fusion'
    q=adapt(b,5.,2.,k)
    p,log=irr.finish(g,m,q)
    _,_,a,c=field(b,k,5.,2.)
    return p,dict(channel=k,shoulder=int(e.sum()),normal=float(a.clip(0,1.1).mean()),
             along=float(c.clip(0,1.).mean()),**{'edge_'+key:val for key,val in means.items()})

def priority(b):
    """Relative ranking, not a probability. Quantities expressed as native voxel lengths or fractions."""
    m=b['mask'];p=b['fusion']
    sensitivity=float(norm((b['edge_fusion']-p)[m]).mean())
    move=float(norm((p-b['bending'])[m]).mean())
    disagreement=float(b['X'][:,5].mean())
    risk=float(np.mean(b['risk']))
    warning=float(np.mean(b['risk']>=.35))
    shoulder=min(errors(b).values())
    priority=shoulder+2.*risk+.1*disagreement+.15*sensitivity
    return dict(priority=priority,move=move,warning=warning,risk=risk,disagreement=disagreement,
                sensitivity=sensitivity,best_edge=shoulder)

def native_basis(g,m,ct):
    from basis21 import ring,tt
    def run(x,mask):
        active,raw=tt.sample(x,mask,ct)
        if (raw.max(-1)<=0).any():raise ValueError('Empty CT profile')
        c=tt.flows(raw,active).mean(0)
        smooth=irr.follow(raw,7,1.,irr.integrate(active))
        h=tt.knot(tt.mix(c,smooth,smooth),mask)
        return irr.finish(x,mask,irr.relaxed(x,mask,h,.065,.05))[0]
    h,m2,e=ring(g,m)
    p=run(g,m);a=run(h,m2)
    # The native path provides the same input for both channel slots. No detector score is inferred.
    return dict(mask=m,edge=e,bending=g,edge_bending=h,native=p,edge_native=a,fusion=p,edge_fusion=a)
