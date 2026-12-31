"""Recompute the previous depth and guarded displacement functions on extra-rim charts."""
from pathlib import Path
import json,numpy as np
import basis21,sheet22,track20,guard26b,profile22,transfer33
def generate(g,m,ct,m7,review):
    b=basis21.basis(g,m,ct,m7,review)
    z,why=sheet22.build22(b);q=z['sheet']
    x,v=profile22.scanlines(q,m,(ct,m7))
    if not v.all():raise ValueError('missing local profiles')
    b.update(profiles=x,valid=v)
    p,r,flags,_=transfer33.proposals(b,transfer33.model())
    a,_,guard,ev=guard26b.apply(b,q,p,r)
    meta=dict(hold='review threshold' if flags['hold'] else flags['previous_guard'] or flags['fallback'] or guard['rejection'] or '',priority=float(flags['priority']),edge=int(b['edge'].sum()),reverted=guard['reverted'])
    active,c=track20.sample(g,m,ct)
    _,d=track20.sample(g,m,m7)
    return dict(bending=g,mask=m,depth=p,guarded=a,active=active,raw=c,prob=d),meta
