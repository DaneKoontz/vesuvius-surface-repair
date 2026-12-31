"""Production of one R33 suggestion on the sealed domain. Review only."""
from review33 import *
import refine33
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
        initial,details=path33.predict(b)
        q,changes=refine33.refine(g,m,b['depth'],initial)
        details.update(changes)
        meta.update(**details);items['R33']=q
        items['initial']=initial
        meta['state']='held'
        if not meta['edge']:meta['hold']=meta['hold'] or 'no shoulder trial'
        if not meta['hold']:
            for key in ['depth','guarded','initial','R33']:
                try:
                    candidate,flag=rv.verify_candidate(source,sl,g,m,items[key],ct,block,ct.shape)
                    check(not rv.support.evidence(ct,candidate[flag].astype('f8'))[0].any(),'weak rounded CT support')
                except ValueError as e:meta['checks'][key]=str(e) or 'failed verification'
                else:meta['checks'][key]=''
            meta['hold']=next((v for v in meta['checks'].values() if v),'')
        if not meta['hold']:meta['state']='preview'
    except (ValueError,np.linalg.LinAlgError,FloatingPointError)as e:meta['hold']=str(e) or 'solver failed'
    return sl,items,meta
