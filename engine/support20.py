"""An exploratory veto for weak, spatially uniform signal in PHerc. 1203's native uint8 scan.
It reports missing evidence. A flagged point is not proof of physical absence or a wrong knot.
"""
import numpy as np
def ball(radius,stride=1):
    v=np.arange(-radius,radius+1,stride)
    xyz=np.stack(np.meshgrid(v,v,v,indexing='ij'),-1).reshape(-1,3)
    return xyz[np.sum(xyz**2,-1)<=radius**2]
def evidence(ct,points,radius=5,stride=1):
    pts=np.asarray(points,dtype=float).reshape(-1,3)
    if not len(pts) or not np.isfinite(pts).all():raise ValueError('No finite coordinates')
    offsets=ball(radius,stride)
    values,ok=ct.sample(pts[:,None,:]+offsets)
    if not ok.all() or not np.isfinite(values).all():raise ValueError('Incomplete CT ball')
    p95=np.quantile(values,.95,axis=1)
    sd=values.std(axis=1,dtype=np.float64)
    weak=(p95<=70)&(sd<=6.)
    return weak,p95,sd
