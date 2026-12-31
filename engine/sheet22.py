"""Round 22. Protect the measured boundary, relieve corroborated compression and space points along the inferred sheet."""
import numpy as np
from facefit import norm
from tension22 import curve,compression
from strain22 import glide
import irregular19 as irr,transport18 as tr,slide16,edge21
def validate(g,m,q):
    if q.shape!=g.shape or not np.isfinite(q).all() or (q<=0).any() or not np.array_equal(q[~m],g[~m]):
        raise ValueError('Invalid geometry or displaced anchor')
    for cell in (q,q.astype('f4').astype(float)):
        if tr.alignment(g,cell)<.20 or irr.surface19.contacts(cell):
            raise ValueError('Unsafe geometry')
def relieve(g,m,p,f):
    v,w=compression(p,m);vf,_=compression(f,m)
    j=np.argmax(v)
    corroboration=np.clip((v[j]-vf[j])/.03,0.,1.)
    blend=corroboration*np.clip((v[j]-.03)/.04,0.,1.)*np.clip((w-.05)/.06,0.,1.)
    q=p.copy()
    if np.any(blend[m]>0):
        r=curve(g,m,.5*(p+f),.02,.15,.1)
        q[m]+=blend[m,None]*(r-p)[m]
    return q,dict(shortening=float(v[j]),opening=float(v[j]-vf[j]),relief=float(blend[m].mean()))
def position(q,m):
    z=glide(q,m,.02,.8)
    return q+slide16.cap(z-q,4.)
def protected(g,m,q):
    r=irr.finish(g,m,q)[0]
    validate(g,m,r)
    return r
def propose22(g,m,p,f,ablations=True):
    validate(g,m,p)
    variants={'adaptive':p}
    info=dict(shortening=0.,opening=0.,relief=0.,fallback='',movement=0.,max_move=0.)
    try:
        q,diagnostic=relieve(g,m,p,f);info.update(diagnostic)
        final=protected(g,m,position(q,m))
        d=norm((final-p)[m]);info.update(movement=float(d.mean()),max_move=float(d.max()))
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        final=p;info.update(fallback=str(exc) or 'numerical error')
    variants['sheet']=final
    if ablations:
        for k,fn in [('relieve',lambda:relieve(g,m,p,f)[0]),('glide',lambda:position(p,m))]:
            try:variants[k]=protected(g,m,fn())
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):variants[k]=p
    return variants,info
def build22(b,ablations=False):
    p,source=edge21.component(b)
    z,info=propose22(b['bending'],b['mask'],p,b['fusion'],ablations)
    return z,{**source,**edge21.priority(b),**info}
