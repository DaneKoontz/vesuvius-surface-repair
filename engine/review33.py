"""Small-hole experiment. Always keep the source separate from a generated preview."""
import json,sys,hashlib,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

import field32,base33,path33
rv=field32.rv
def check(x,message):
    if not x:raise ValueError(message)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
class Strict(rv.LocalField):
    def sample(self,p):
        v,ok=super().sample(p)
        if not ok.all():raise ValueError('missing samples on '+self.channel)
        return v,ok
def fields(g,ctpath,m7path):
    fs=[]
    for k,path in [('ct',ctpath),('m7',m7path)]:
        f=Strict(path,np.stack([g-65,g+65]));f.channel=k;fs.append(f)
    return fs
def locate(source,row,column,block):
    check(source.shape[:2]==block.shape and block.dtype==bool,'bad exclusion mask')
    check(block.size<=2000000,'grid size')
    for t,_ in rv.whole.components(source,block):
        if (row,column)!=(t['row'],t['column']):continue
        check(not t['skip'],t['skip'])
        y,x,h,w=row,column,t['height'],t['width']
        check(12<=t['n']<=91 and min(h,w)>=3 and max(h,w)<=19,'outside experimental small-hole range')
        check(min(y,x,len(source)-h-y,source.shape[1]-w-x)>=3,'incomplete third rim')
        sl=np.s_[y-3:y+h+3,x-3:x+w+3]
        check(not block[sl].any(),'excluded area')
        g,m=rv.irr.initialize(source[sl])
        check(int(m.sum())==t['n'] and m[3:-3,3:-3].sum()==t['n'],'third rim interrupted')
        return sl,g,m
    raise ValueError('no matching enclosed component')
def register(s,chart,ctpath,m7path,dst):
    if s=='0500P2':check(rv.prev.ACQUISITIONS.setdefault(s,field32.P2)==field32.P2,'P2 mismatch')
    rv.prev.validate(chart,ctpath,m7path,dst,s)
    check(not any(p.name.lower().startswith(('mask.','mask_'))for p in chart.iterdir()),'unresolved source mask')
    check(rv.digest(ROOT/'coefficients/locked.json')=='1667e0ce8092be4d101e5442da3704098f6e3c95d2b36446ea58b64ef0a16aca','weights changed')
def estimate(source,s,row,column,ctpath,m7path,block):
    sl,g,m=locate(source,row,column,block)
    _,_,_,shape,limit=rv.prev.ACQUISITIONS[s]
    lo=np.floor(g.min((0,1))).astype(int)-88;hi=np.ceil(g.max((0,1))).astype(int)+89
    check((lo>=0).all()and(hi[::-1]<=shape).all()and all(((hi[2]-1)//n+1)*n<limit for n in (128,192)),'bounds')
    items=dict(mask=m,bending=g)
    meta=dict(hold='',state='unavailable',n=int(m.sum()),checks={})
    try:
        ct,m7=fields(g,ctpath,m7path)
        b,prior=base33.generate(g,m,ct,m7,json.loads(rv.prev.WEIGHTS.read_text()))
        meta.update(**prior)
        items.update(guarded=b['guarded'],depth=b['depth'])
        q,details=path33.predict(b)
        meta.update(**details);items['R33']=q
        meta['state']='held'
        if not meta['edge']:meta['hold']=meta['hold'] or 'no shoulder trial'
        if not meta['hold']:
            for key in ['depth','guarded','R33']:
                try:
                    candidate,flag=rv.verify_candidate(source,sl,g,m,items[key],ct,block,ct.shape)
                    check(not rv.support.evidence(ct,candidate[flag].astype('f8'))[0].any(),'weak rounded CT support')
                except ValueError as e:meta['checks'][key]=str(e) or 'failed verification'
                else:meta['checks'][key]=''
            meta['hold']=next((v for v in meta['checks'].values() if v),'')
        if not meta['hold']:meta['state']='preview'
    except (ValueError,np.linalg.LinAlgError,FloatingPointError)as e:meta['hold']=str(e) or 'solver failed'
    return sl,items,meta
