"""Stage-aware guard candidate. No reference masks or site identifiers at inference."""
import numpy as np
from scipy.spatial import cKDTree
from triangles18v2 import overlap,norm
import transport18 as tr,guard18v2 as local_guard
from facefit import S
def contact_pairs(p,alternate=False):
    # Construct both triangles in each cell, including the fixed chart rim.
    j=np.arange(np.prod(p.shape[:2])).reshape(p.shape[:2])
    a,b,c,d=(t.ravel() for t in (j[:-1,:-1],j[1:,:-1],j[:-1,1:],j[1:,1:]))
    faces=((a,b,d),(a,d,c)) if alternate else ((a,b,c),(d,c,b))
    ids=np.concatenate([np.stack(t,-1) for t in faces])
    pts=p.reshape(-1,3)[ids]
    low,high=pts.min(1),pts.max(1)
    mid=(low+high)/2;rad=norm(high-low)/2
    pairs=cKDTree(mid).query_pairs(2.*rad.max()+1.e-6,output_type='ndarray')
    l,r=pairs.T
    keep=np.all((low[l]<=high[r]+1.e-6)&(high[l]+1.e-6>=low[r]),1)
    l,r=l[keep],r[keep]
    other=~np.any(ids[l,:,None]==ids[r,None,:],axis=(1,2))
    l,r=l[other],r[other]
    if len(l)==0:return set()
    hit=overlap(pts[l],pts[r])
    return set(zip(l[hit].tolist(),r[hit].tolist()))

def contacts(p):
    return {(k,a,b) for k in (0,1) for a,b in contact_pairs(p,k)}

def execute(g,ct,model):
    # Keep the old decision exactly when only the final edge proposal needs protection.
    state=tr.track(g,tr.strips(g,ct))
    z,h,info=state
    p,flow=tr.protect(g,z)
    s=tr.score(model,tr.features(tr.profiles(p,ct)))
    q,support,edge=tr.place(g,p,s)
    before=[contacts(p),contacts(q)]
    after=before
    decision='global'
    added=[0,0]
    fw=ew=None
    if flow<1.:
        local=local_guard.solve(g,ct,model,state)
        alt=[contacts(local['track']),contacts(local['proposal'])]
        added=[len(a-b) for a,b in zip(alt,before)]
        if any(added):
            decision='global_new_contact_guard'
        else:
            decision='local_on_tracking_conflict'
            p,q,s,support=local['track'],local['proposal'],local['scores'],local['support']
            fw,ew=[float(local[k][S].mean()) for k in ('weights_flow','weights_edge')]
            after=alt
    info.update(branch=decision,original_flow_factor=float(flow),original_edge_factor=float(edge),
                mean_local_flow_weight=fw,mean_local_edge_weight=ew,
                min_alignment=tr.alignment(g,q),support_mean=float(support.mean()),
                low_support=int((support<.65).sum()),contact_counts=list(map(len,after)),
                rejected_new_contact_counts=added,review_required=bool(flow<1 or edge<1 or any(after)))
    return dict(track=p,proposal=q,h=h,scores=s,support=support,info=info)
