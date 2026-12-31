"""Find a connected layer by matching neighboring profiles in four directions.
No site, scroll identity, true depths or peer charts enter the estimator.
"""
import numpy as np
from scipy import ndimage as nd
import mend,track20
from facefit import dot,norm
Z=np.arange(-22,23,dtype=np.float32)
def layer_cost(b,ctweight):
    c,d=b['raw'],b['prob'];sl=slice(26,71)
    # Contrast relative to the adjacent shoulders in each native CT profile.
    ct=nd.gaussian_filter(c.astype('f4'),(.65,.65,1.35))
    h=.5*(ct[:,:,19:64]+ct[:,:,33:78])
    local=np.tanh((ct[:,:,sl]-h)/26.)
    det=nd.gaussian_filter(d.astype('f4'),(.65,.65,1.15))[:,:,sl]/255.
    return -(local*ctweight+det*(1-ctweight))
def direction(z,penalty,reach=4):
    # Independent paths in each column. Incoming costs exclude the site's own cost.
    a=np.zeros_like(z);v=np.zeros_like(z[0])
    for k in range(1,len(z)):
        v[:]=a[k-1]+z[k-1];cur=a[k];cur[:]=v
        for d in range(1,reach+1):
            w=np.float32(penalty*d*d)
            np.minimum(cur[:,d:],v[:,:-d]+w,out=cur[:,d:])
            np.minimum(cur[:,:-d],v[:,d:]+w,out=cur[:,:-d])
        cur-=cur.min(1,keepdims=True)
    return a
def offset(b,penalty=.115,prior=.0018,ctweight=.3,tau=.33):
    m=b['mask'];g=b['bending'];a=b['guarded']
    z0=mend.dense(dot(a-g,mend.normals(g))[...,None],5)[...,0].astype('f4')
    z=layer_cost(b,ctweight)+prior*(Z-z0[...,None])**2
    z[~b['active']]=np.where(Z==0,0.,1e4)
    s=z.copy()
    for axis in (0,1):
        r=z.swapaxes(0,axis)
        s+=.5*(direction(r,penalty)+direction(r[::-1],penalty)[::-1]).swapaxes(0,axis)
    w=np.exp((s.min(-1,keepdims=True)-s)/tau)
    center=(w@Z)/w.sum(-1)
    # Enforce exact zero displacement outside missing cells; downsample sub-knot tracking.
    return track20.knot(nd.gaussian_filter(center,1.),m)
