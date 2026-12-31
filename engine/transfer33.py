"""R33 research adaptation of our method26 for small holes, with the same fitted weights."""
import numpy as np,json
from pathlib import Path
import clues26 as c,shear26 as sh,alert26 as risk,sheet22,depth23
from facefit import norm
ROOT=Path(__file__).resolve().parents[1]
def model():
    return json.loads((ROOT/'coefficients/locked.json').read_text())
def proposals(b,w):
    m=b['mask'];g=b['bending'];v=b['valid'];x=b['profiles']
    if m.dtype!=bool or m.shape!=g.shape[:2] or not (12<=int(m.sum())<=91 or int(m.sum())==121):raise ValueError('mask')
    if x.shape!=(2,*m.shape,37) or not v[m].all() or (~m&v).sum()<8 or not np.isfinite(x[:,v]).all():raise ValueError('profile coverage')
    z,info=sheet22.build22(b);q=z['sheet'];hold=int(info['priority']>json.loads((ROOT/'coefficients/policy.json').read_text())['limit'])
    d,di=depth23.refine(g,m,q,x,v)
    base=q if hold else d['depth']
    sheet22.validate(g,m,base)
    a=c.data(b,q,base);n=a['normals']
    X=c.orient(a,m);h=c.estimate(X,w['normal'])
    h=1.5*np.tanh(.5*c.smooth(h,m,.8))
    t=sh.predict(sh.geometry(b,q,base,'edge'),n,w['tangent'])
    t=c.smooth(t,m,1.);t=t/np.maximum(1.,norm(t)[:,None])
    change=h[:,None]*n+t
    raw=base.copy();raw[m]+=change
    warn=risk.predict(risk.features(b,q,a),w['priority'])
    if not np.isfinite(warn).all() or not np.isfinite(change).all() or (norm(change)>2.5000001).any():raise ValueError('unstable estimate')
    fallback=''
    # A conservative cap on total change. Reject a risky update as a whole rather than moving anchors.
    try:sheet22.validate(g,m,raw)
    except ValueError as exc:raw=base.copy();fallback=str(exc)
    return base,raw,dict(hold=hold,priority=float(info['priority']),previous_guard=info['fallback'] or di['guard23'],
        fallback=fallback,shift=float(norm((raw-base)[m]).mean()),peak=float(norm((raw-base)[m]).max())),dict(earlier=b['risk'],alert=warn)
