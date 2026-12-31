"""One R33 candidate, tested in two registered domains. All outputs require human review."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]

import final33 as first,curve34,path33,basis21,profile22,method26,track20,repair27 as app
from review33 import rv,register,locate,fields,check,digest
def guarded(source,sl,g,m,q,ct,blocked):
    try:
        grid,f=rv.verify_candidate(source,sl,g,m,q,ct,blocked,ct.shape)
        check(not rv.support.evidence(ct,grid[f].astype('f8'))[0].any(),'weak rounded CT support')
    except (ValueError,FloatingPointError,np.linalg.LinAlgError)as e:return str(e) or 'verification failed'
    return ''
def small(source,s,row,column,ctroot,mroot,block):
    sl,b,stats=first.estimate(source,s,row,column,ctroot,mroot,block)
    g=b['bending'];m=b['mask']
    data={k:b[k]for k in ('bending','mask','depth','guarded')if k in b}
    rec=dict(domain='small',base_state=stats['state'],base_hold=stats['hold'],state=stats['state'],hold=stats['hold'],n=int(m.sum()))
    for k in ['priority','rim']:rec[k]=stats.get(k)
    if 'R33' in b:
        data['previous']=b['R33']
        try:
            q,stat=curve34.repair(g,m,b['R33'],stats['rim'])
            rec.update(stat);data['candidate']=q
            if not rec['base_hold']:
                ct,_=fields(g,ctroot,mroot)
                reason=guarded(source,sl,g,m,q,ct,block)
                if reason:rec.update(hold=reason,state='held')
        except (ValueError,np.linalg.LinAlgError,FloatingPointError)as e:
            rec.update(hold=str(e)or'curvature failure',state='unavailable')
    return sl,data,rec
def compute_legacy(g,m,ct,det):
    b=basis21.basis(g,m,ct,det,json.loads(rv.prev.WEIGHTS.read_text()))
    z,why=rv.sheet22.build22(b)
    x,v=profile22.scanlines(z['sheet'],m,(ct,det))
    if not v.all():raise ValueError('incomplete profiles')
    b.update(profiles=x,valid=v)
    p,info=app.forecasts(b)
    reason=('geometry fallback' if why['fallback']else info['shared'])or info['rejected']or''
    return p['R25'],p['R26B'],reason,info
def control_limits(g,s):
    _,_,_,shape,limit=rv.prev.ACQUISITIONS[s]
    lo=np.floor(g.min((0,1))).astype(int)-88;hi=np.ceil(g.max((0,1))).astype(int)+89
    check((lo>=0).all()and(hi[::-1]<=shape).all()and all(((hi[2]-1)//n+1)*n<limit for n in (128,192)),'bounds')
def large(source,s,row,column,ctroot,mroot,block):
    # Keep the deployed two-ring prediction separate from the matched three-ring prediction.
    sl2,g2,m2=rv.select(source,row,column,block)
    y,x=sl2[0].start-1,sl2[1].start-1;j,i=sl2[0].stop+1,sl2[1].stop+1
    check(min(y,x,len(source)-j,source.shape[1]-i)>=0,'missing third rim')
    sl=np.s_[y:j,x:i];check(not block[sl].any(),'excluded area')
    g,m=rv.irr.initialize(source[sl]);check(np.array_equal(np.pad(m2,1),m),'incomplete third rim')
    control_limits(g,s);control_limits(g2,s)
    rec=dict(domain='large',base_state='unavailable',base_hold='',state='unavailable',hold='',n=int(m.sum()))
    data=dict(mask=m,bending=g)
    def surround(v):
        x=g.copy();x[m]=v[m2];return x
    try:
        ct2,d2=fields(g2,ctroot,mroot)
        depth2,a2,reason2,info=compute_legacy(g2,m2,ct2,d2)
        data.update(previous=surround(a2),depth=surround(depth2),bending2=surround(g2))
        reason2=reason2 or guarded(source,sl2,g2,m2,depth2,ct2,block)or guarded(source,sl2,g2,m2,a2,ct2,block)
        rec.update(base_hold=reason2,base_state='held' if reason2 else 'preview',priority2=info['priority'])
        del ct2,d2
        ct,det=fields(g,ctroot,mroot)
        p,a,reason,info=compute_legacy(g,m,ct,det)
        data.update(guarded=a,depth3=p)
        active,c=track20.sample(g,m,ct);_,d=track20.sample(g,m,det)
        q,details=path33.predict(dict(bending=g,mask=m,depth=p,guarded=a,active=active,raw=c,prob=d))
        data['candidate']=q
        hold=reason2 or reason or guarded(source,sl,g,m,p,ct,block)or guarded(source,sl,g,m,a,ct,block)or guarded(source,sl,g,m,q,ct,block)
        rec.update(state='held'if hold else'preview',hold=hold,priority=info['priority'],rim=details['rim'])
    except (ValueError,FloatingPointError,np.linalg.LinAlgError)as e:
        msg=str(e)or'forecast failure'
        if rec['base_state']=='unavailable':rec['base_hold']=msg
        rec.update(hold=msg,state='unavailable')
    return sl,data,rec
def run(source,s,row,column,ctroot,mroot,block):
    check(source.shape[:2]==block.shape and block.dtype==bool and block.size<=2000000,'invalid exclusion map or dimensions')
    for rec,_ in rv.whole.components(source,block):
        if (rec['row'],rec['column'])!=(row,column):continue
        check(not rec['skip'],rec['skip'])
        check(12<=rec['n']<=146,'outside studied size')
        return (small if rec['n']<92 else large)(source,s,row,column,ctroot,mroot,block)
    raise ValueError('no matching component')
