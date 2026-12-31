"""Review and optionally export one isolated, explicitly selected surface gap to a new, flagged tifxyz copy."""
from pathlib import Path
import os,sys,json,argparse,csv,tempfile
ROOT=Path(__file__).resolve().parents[1]

import repair23 as prev
from repair23 import np,whole,irr,sheet22,support,read_array,read_chart,save_chart,digest,LocalField
from PIL import Image
def manifest(folder):
    return {f:digest(folder/f) for f in ('x.tif','y.tif','z.tif','meta.json')}
def samebits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def select(source,row,column,blocked):
    if blocked.shape!=source.shape[:2]:raise ValueError('blocked mask shape')
    for record,sl in whole.components(source,blocked):
        if (record['row'],record['column'])!=(row,column):continue
        if record['skip']:raise ValueError(record['skip'])
        if not 92<=record['n']<=146:raise ValueError('Outside validated size range')
        cut=source[sl].astype(float)
        g,m=irr.initialize(cut)
        if int(m.sum())!=record['n']:raise ValueError('unexpected mask')
        return sl,g,m
    raise ValueError('No isolated interior gap at the specified zero-based bounding box origin')
def proposal(g,m,ct,m7):
    b=prev.basis21.basis(g,m,ct,m7,json.loads(prev.WEIGHTS.read_text()))
    z,why=sheet22.build22(b)
    if why['fallback']:raise ValueError('earlier geometry fallback')
    limit=json.loads(prev.POLICY.read_text())['limit']
    q,stage=prev.guarded23(g,m,z['sheet'],ct,m7,why['priority'],limit)
    if not stage['applied']:raise ValueError(stage['reason'])
    return q,dict(priority=why['priority'],limit=limit,**stage)
def verify_candidate(source,sl,g,m,proposal,ct,block,shape):
    sheet22.validate(g,m,proposal)
    if not samebits(source[sl][~m],g[~m].astype(source.dtype)):raise ValueError('changed rim')
    q=source.copy();q[sl][m]=proposal[m].astype(source.dtype)
    changed=np.zeros(source.shape[:2],bool);changed[sl]=m
    if (whole.positive(source)&changed).any() or (block&changed).any():raise ValueError('protected point changed')
    if not samebits(source[~changed],q[~changed]):raise ValueError('source alteration')
    if not np.array_equal(whole.positive(q),whole.positive(source)|changed):raise ValueError('unexpected added positions')
    if (q[changed][:,::-1]>=np.asarray(shape)).any():raise ValueError('outside source volume')
    if support.evidence(ct,proposal[m])[0].any() or support.evidence(ct,proposal[~m])[0].any():raise ValueError('weak CT support')
    if whole.contacts_in_chart(q,changed):raise ValueError('chart contact')
    return q,changed
def package(temp,source,meta,q,mask,blocked):
    # Sidecar kept outside the coordinate chart so it cannot become an input segmentation mask.
    dst=temp/'candidate.tifxyz';save_chart(dst,q,meta)
    saved,_=read_chart(dst);flag=temp/'filled_for_review.tif'
    Image.fromarray(mask.astype('u1')*255).save(flag)
    check=read_array(flag)
    if not np.array_equal(check,mask.astype('u1')*255):raise ValueError('flag readback')
    if not samebits(source[~mask],saved[~mask]) or not samebits(saved,q):raise ValueError('coordinate readback')
    if (mask&blocked).any() or (mask&whole.positive(source)).any():raise ValueError('invalid fill')
    if not np.array_equal(whole.positive(saved)&~whole.positive(source),mask):raise ValueError('unflagged change')
    with (temp/'filled.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row','column','x','y','z','review_required'])
        for i,j in np.argwhere(mask):w.writerow([int(i),int(j),*map(float,saved[i,j]),1])
    return dict(output=manifest(dst),mask_sha256=digest(flag),table_sha256=digest(temp/'filled.csv'))
