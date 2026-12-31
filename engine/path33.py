"""Experimental anchored depth repair for 12–91 point gaps and a separate square diagnostic."""
import numpy as np
from facefit import dot
import mend,gradient33,ridge33
def predict(b):
    g=b['bending'];m=b['mask'];p=b['depth'];a=b['guarded'];n=mend.normals(g)
    z=dot(.5*(a+p)-g,n)
    # Align the broad and narrow windows along the same trial patch.
    u=gradient33.combine(b,gradient33.measure(b,6,.65),.15)
    v=gradient33.combine(b,gradient33.measure(b,13,.85),.15)
    w=ridge33.offset(b,.12,.0003,.25)
    if not np.isfinite([u,v,w]).all():raise ValueError('invalid path estimate')
    # If the observed rim response is poor, or a putative warp is very large, taper to zero.
    quality=float(b['prob'][~b['active'],46:51].mean()/255.)
    excursion=float(np.abs(u-z).max())
    gain=float(.65*np.clip((quality-.2)/.2,0.,1.)*np.clip(1.-(excursion-6.)/6.,0.,1.))
    shift=gain*5.*np.tanh((.8*(.7*u+.3*v-z)+.2*(w-z))/5.)
    out=.75*p+.25*a
    out[m]+=shift[m,None]*n[m]
    out[~m]=g[~m]
    if not np.isfinite(out).all() or abs(shift).max()>3.250001:raise ValueError('depth correction bound')
    return out,dict(rim=quality,excursion=excursion,gain=gain,peak=float(abs(shift).max()))
