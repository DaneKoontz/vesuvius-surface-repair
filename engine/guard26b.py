"""Exploratory suppression of updates under multi-band detector ambiguity. Inputs are all reference-free."""
import numpy as np
from scipy.ndimage import distance_transform_edt
import mend,sheet22
from facefit import dot,norm
def gate(profiles,offset,m):
    if profiles.shape!=(int(m.sum()),37)or m.dtype!=bool or len(offset)!=len(profiles) or not np.isfinite(profiles).all() or not np.isfinite(offset).all():raise ValueError('bad local detector profile')
    if profiles.min()<-1.e-6 or profiles.max()>255.00001 or np.max(np.abs(offset))>17.:raise ValueError('invalid detector units or depth')
    t=18.+offset;i=np.floor(t).astype(int);a=t-i;j=np.arange(len(t))
    center=((1-a)*profiles[j,i]+a*profiles[j,i+1])/255.
    high=profiles>=.5*255.
    runs=(high&~np.pad(high[:,:-1],((0,0),(1,0)))).sum(1)
    stop=(center<.1)&(runs>=2)
    weight=np.ones_like(center)
    if stop.any():
        keep=np.ones_like(m);keep[m]=~stop
        weight=np.minimum(1.,distance_transform_edt(keep)[m]/2.)
    return weight,center,runs
def apply(b,sheet,base,proposal):
    m=b['mask'];g=b['bending']
    if not b['valid'][m].all():raise ValueError('missing detector data')
    for a in (base,proposal):sheet22.validate(g,m,a)
    if not np.array_equal(sheet[~m],g[~m]):raise ValueError('invalid reference frame')
    offset=dot((base-sheet)[m],mend.normals(sheet)[m])
    weight,center,runs=gate(b['profiles'][1,m],offset,m)
    delta=(proposal-base)[m];mag=norm(delta)
    flat=float((weight@mag)/mag.sum())if mag.sum()>0 else 1.
    def step(w):
        q=base.copy();q[m]+=w[:,None]*delta
        try:sheet22.validate(g,m,q)
        except ValueError as e:return base.copy(),str(e)
        return q,''
    alternative,bad=step(weight);uniform,other=step(np.full_like(weight,flat))
    if not np.array_equal(alternative[m][weight==0],base[m][weight==0]):raise ValueError('veto failed')
    return alternative,uniform,dict(reverted=int((weight==0).sum()),partial=int(((weight>0)&(weight<1)).sum()),full=int((weight==1).sum()),rejection=bad,control_rejection=other,control_scale=flat,original=float(mag.sum()),adjusted=float(norm((alternative-base)[m]).sum()),control=float(norm((uniform-base)[m]).sum())),np.stack([weight,center,runs])
