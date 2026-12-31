"""Adaptive curvature continuation. Never uses a chart ID, scroll name, or hidden coordinate."""
import basis21,plate34,numpy as np
from facefit import norm
def continuation(g,m):
    return plate34.surface(g,m,degree=3,mixed=3.)
def motion(g,m):
    h,m2,e=basis21.ring(g,m)
    if not e.any():raise ValueError('missing shoulder test')
    held=continuation(h,m2)-h;dh=held[e];y=(g-h)[e]
    ratio=float((dh*y).sum()/max(1.e-9,(dh*dh).sum()))
    delta=continuation(g,m)-g
    delta=delta/np.maximum(norm(delta)[...,None]/4.,1.)
    return delta,ratio
def blend(g,m,candidate,strength):
    shift,r=motion(g,m)
    weight=float(np.clip((strength-.26)/.20,0,1))
    fraction=float((1.-weight)*np.clip(.5+.5*r,0,1)+.25*weight*np.clip(r,-.35,1.))
    out=g.copy();out[m]=g[m]+weight*(candidate-g)[m]+fraction*shift[m]
    if not np.isfinite(out).all():raise ValueError('non-finite surface')
    return out,dict(edge_scale=r,scan_weight=weight,curve_weight=fraction)
def repair(g,m,old,rim):
    target,stats=blend(g,m,old,rim)
    peak=float(norm((old-g)[m]).max())
    taper=float(np.clip((8.-peak)/4.,0.,1.))
    q=old.copy();q[m]+=taper*(target-old)[m]
    if not np.array_equal(q[~m],g[~m]):raise ValueError('changed anchor')
    return q,dict(stats,taper=taper,old_peak=peak)
