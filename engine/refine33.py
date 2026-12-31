"""Final R33 step. Attenuate small moves on predictable visible shoulders."""
import numpy as np
from scipy.ndimage import gaussian_filter
from facefit import dot,norm
import mend,basis21,path33
def refine(g,m,p,a):
    h,_,edge=basis21.ring(g,m)
    def confidence(x):return .15+.85*x*x/(x*x+.09)
    # Estimate how hard it is to bend across the known shoulder without using its points.
    shoulder=float(norm((g-h)[edge]).mean()) if edge.any()else 0.
    step=norm(p-g)
    local=gaussian_filter(step,1.)/np.maximum(gaussian_filter(m.astype(float),1.),1.e-6)
    radial=np.minimum(confidence(.5*(float(step[m].mean())+local)),confidence(shoulder))
    n=mend.normals(g)
    delta=p-g+.70*(a-p)
    normal=dot(delta,n)[...,None]*n
    r=g.copy()
    r[m]+=(radial[...,None]*normal+.45*(delta-normal))[m]
    if not np.isfinite(r).all():raise ValueError('nonfinite damped prediction')
    return r,dict(shoulder=shoulder,normal_weight=float(radial[m].mean()),tangent_weight=.45)
def predict(b):
    a,info=path33.predict(b)
    # Keep the earlier 121-point diagnostic on its own validated computation path.
    if int(b['mask'].sum())==121:return a,info
    if not 12<=int(b['mask'].sum())<=91:raise ValueError('small-hole range')
    out,stat=refine(b['bending'],b['mask'],b['depth'],a)
    return out,dict(**info,**stat)
