"""Keep the CT search surface separate from both outputs. Preserve the supplied rim."""
import numpy as np
from scipy import ndimage as nd
import transport18 as tr,fold18v2 as pilot,guard18v2 as local,context19 as cx
from facefit import dot,norm,S
from fold18v2 import contacts
HEAD_SHA='201bb003c3116a65550cebad2df296ae4bfb959305bec174344e6a794448d85c'

def vertices(shape,k,num):
    n,m=shape
    side,cell=divmod(num,(n-1)*(m-1))
    y,x=divmod(cell,m-1)
    a,b,c,d=(y,x),(y+1,x),(y,x+1),(y+1,x+1)
    return (((a,b,d),(a,d,c)) if k else ((a,b,c),(d,c,b)))[side]

def fixed_contacts(pairs,movable):
    return {(k,i,j) for k,i,j in pairs if not any(movable[pos] for t in (i,j) for pos in vertices(movable.shape,k,t))}

def repair(g,p,movable=None):
    """Contract only proposals near new contacts or orientation violations."""
    if g.shape!=p.shape or g.ndim!=3 or g.shape[-1]!=3:raise ValueError('expected paired XYZ patches')
    if movable is None:
        movable=np.zeros(g.shape[:2],bool);movable[S]=True
    if movable.shape!=g.shape[:2] or not np.array_equal(g[~movable],p[~movable]):raise ValueError('Fixed knots')
    if not np.isfinite(p).all() or np.min(g)<=0:raise ValueError('Invalid coordinates')
    allowed=contacts(g)
    weights=np.ones(movable.shape)
    q=p.copy()
    for k in range(21):
        added=contacts(q)-allowed
        cos=dot(tr.unit(tr.normals4(g)),tr.unit(tr.normals4(q)))
        bad=(cos<.2).any(0)
        if not added and not bad.any() and (q>0).all():
            return q,dict(iterations=k,adjusted=int((norm(p-q)>1.e-6).sum()),full_fallback=bool(k==20))
        active=np.any(q<=0,-1)
        for turn,i,j in added:
            for f in (i,j):
                for pos in vertices(active.shape,turn,f):active[pos]=True
        for y,x in np.ndindex(2,2):active[1+y:1+y+bad.shape[0],1+x:1+x+bad.shape[1]]|=bad
        active&=movable
        if not active.any():raise ValueError('Unresolvable contact on fixed perimeter')
        weight=nd.gaussian_filter(nd.maximum_filter(active.astype(float),3),1.2)
        weights*=1.-.5*weight
        q=(g+weights[...,None]*(p-g)) if k<19 else g.copy()
        q[~movable]=g[~movable]
    raise ValueError('Contact correction')

def controls(g,ct,base):
    # One evaluation of the optical flow shared by the two previous rules.
    state=tr.track(g,tr.strips(g,ct))
    z,h,diag=state
    p,flow=tr.protect(g,z)
    s=tr.score(base,tr.features(tr.profiles(p,ct)))
    q,support,edge=tr.place(g,p,s)
    rules=dict(track18=p,face18=q)
    branch='global'
    if flow<1.:
        proposal=local.solve(g,ct,base,state)
        if any(contacts(proposal[k])-contacts(old) for k,old in [('track',p),('proposal',q)]):
            branch='global_new_contact_guard'
        else:
            p,q=proposal['track'],proposal['proposal']
            s,support=proposal['scores'],proposal['support']
            branch='local_on_tracking_conflict'
    rules.update(track18v2=p,face18v2=q)
    # If the previous rule rejected the entire local fit, retain that control for
    # comparison and let the two output screens localize the newly created conflicts.
    if branch=='global_new_contact_guard':
        p,s,support=proposal['track'],proposal['scores'],proposal['support']
    return rules,p,s,h,support,dict(branch=branch,original_flow_factor=flow,original_edge_factor=edge,
             flow_converged=bool(diag['fit']['converged']),peak_flow=float(diag['peak_flow']))

def execute(g,ct,base,head):
    rules,search,s,h,support,info=controls(g,ct,base)
    track,safety=repair(g,search)
    refined=cx.predict(head,s,h)
    dz=cx.choose(s,refined,1.,1.5)
    raw=search.copy();raw[S]+=tr.mend.normals(search)[S]*dz[...,None]
    # Keep the historical global fold threshold on newly computed depth proposals.
    if info['original_flow_factor']<1.:
        p,weight=local.local(g,raw)
        scale=float(weight[S].mean())
    else:p,scale=tr.protect(g,raw)
    face,screen=repair(g,p)
    rim=np.ones(g.shape[:2],bool);rim[S]=False
    for q in (track,face):
        if (q[...,::-1]>=ct.shape).any() or not np.array_equal(q[rim],g[rim]):raise ValueError('Bounds or rim')
        if tr.alignment(g,q)<.20 or contacts(q)-contacts(g):raise ValueError('Output contact check')
    pair=contacts(g)
    info.update(edge_factor=scale,seed_contacts=len(pair),fixed_contacts=len(fixed_contacts(pair,~rim)),
        track_contacts=len(contacts(track)),face_contacts=len(contacts(face)),track_adjusted=safety['adjusted'],
        face_adjusted=screen['adjusted'],fallback=bool(screen['full_fallback'] or safety['full_fallback']),
        review_required=bool(any((pair,screen['adjusted'],safety['adjusted'],scale<1.,info['original_flow_factor']<1.,
                                  not info['flow_converged']))))
    return dict(**rules,track19=track,face19=face,support=support,info=info)
