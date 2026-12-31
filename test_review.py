"""Offline, disposable acceptance tests with the N012 cache. Never edit the real source."""
from pathlib import Path
import argparse, json, shutil, tempfile
import numpy as np
from PIL import Image
import surface as sf
import review_copy as rc


def run(cache):
    if not __debug__:raise ValueError('Run without -O.')
    rows=[]
    def passed(name):
        rows.append(name)
        print('OK',name,flush=True)
    def refuse(name,action):
        try:action()
        except (OSError,ValueError,KeyError,TypeError)as e:
            if not str(e):raise
            passed(name)
        else:raise AssertionError('Unexpected acceptance of '+name)
    cache=cache.resolve()
    for f in sf.example_files('N012')['files']:sf.prepare(cache,f,False)
    chart,ct,m7,_,s,y,x=sf.paths('N012',cache,None)
    manifest=sf.rv.manifest(chart)
    with tempfile.TemporaryDirectory(prefix='surface-check-')as folder:
        tmp=Path(folder);dst=tmp/'test output';unused=tmp/'new'
        a=sf.rv.read_chart(chart)[0]
        plan=rc.plan(chart,None,s,y,x,ct,m7)
        assert plan['positions']==25 and all(t['header_match'] for t in plan['level_zero_zyx'].values())
        passed('geometry and tile inventory')
        refuse('wrong scan',lambda:rc.local(chart,ct,m7,unused,'1447',y,x,make_copy=True))
        refuse('wrong location',lambda:rc.local(chart,ct,m7,unused,s,y+1,x,make_copy=True))
        refuse('output inside chart',lambda:rc.local(chart,ct,m7,chart/'forbidden',s,y,x,make_copy=True))
        refuse('local CT used twice',lambda:rc.local(chart,ct,ct,unused,s,y,x,make_copy=True))
        assert not hasattr(sf,'replay')
        passed('no archive replay entry point')
        refuse('control as example',lambda:sf.example_files('K030'))
        refuse('malformed size',lambda:rc.local(chart,ct,m7,unused,s,-1,x,make_copy=True))
        block=tmp/'protect.tif';z=np.zeros(a.shape[:2],dtype=np.uint8)
        Image.fromarray(z[:-1]).save(block)
        refuse('wrong mask shape',lambda:rc.read_inputs(chart,block))
        z[y,x]=255;Image.fromarray(z).save(block)
        refuse('protected gap',lambda:rc.local(chart,ct,m7,unused,s,y,x,block,True))
        z[:]=0;z[y-2,x]=1;Image.fromarray(z).save(block)
        refuse('protected rim',lambda:rc.local(chart,ct,m7,unused,s,y,x,block,True))
        assert not unused.exists()
        clone=tmp/'owned.tifxyz';shutil.copytree(chart,clone)
        file=clone/'meta.json';meta=rc.load(file)
        rc.save(file,dict(meta,scale=[1,1]))
        refuse('incompatible grid pitch',lambda:rc.read_inputs(clone,None))
        rc.save(file,dict(meta,acquisition='20000000000000'))
        refuse('wrong acquisition',lambda:rc.local(clone,ct,m7,unused,s,y,x,make_copy=True))
        rc.save(file,dict(meta,channels=['valid']))
        refuse('unresolved validity channel',lambda:rc.read_inputs(clone,None))
        rc.save(file,meta)
        extra=clone/'mask.tif';Image.fromarray(z).save(extra)
        refuse('unresolved embedded mask',lambda:rc.read_inputs(clone,None))
        extra.unlink()
        channel=clone/'x.tif';original=channel.read_bytes()
        Image.fromarray(z).save(channel)
        refuse('non-float XYZ',lambda:rc.read_inputs(clone,None))
        b=a[:,:,0].copy();b[0,0]=np.nan;Image.fromarray(b).save(channel)
        refuse('nonfinite coordinate',lambda:rc.read_inputs(clone,None))
        channel.write_bytes(original)
        missing=tmp/'empty';missing.mkdir()
        (missing/'.zarray').write_text('{}')
        refuse('wrong level header',lambda:rc.local(chart,missing,m7,unused,s,y,x,make_copy=True))
        shutil.copyfile(ct/'.zarray',missing/'.zarray')
        z0=rc.local(chart,missing,m7,tmp/'unavailable',s,y,x,make_copy=True)
        assert not z0['exported'] and z0['state']=='unavailable' and len(list((tmp/'unavailable').iterdir()))==1
        passed('no CT means no candidate')
        z[:]=0;z[0,0]=255;Image.fromarray(z).save(block)
        r=rc.local(chart,ct,m7,dst,s,y,x,block,True)
        assert r['state']=='preview' and r['exported']==25 and r['accepted']==0
        summary=rc.verify_output(chart,dst,block)
        assert summary['verified'] and summary['known']==126178 and summary['unchanged']==317351
        passed('local review with distant exclusion and independent reread')
        meta=rc.load(dst/'candidate.tifxyz/meta.json')
        assert r['status_label']==meta['status_label']==summary['status_label']==rc.STATUS
        assert meta['validation_status']==summary['validation_status']==r['validation_status']=='pending'
        assert rc.STATUS in (dst/'review.html').read_text() and rc.STATUS in (dst/'REVIEW_ONLY.txt').read_text()
        passed('consistent pending status across chart, receipt, inspector and notes')
        refuse('overwrite',lambda:rc.local(chart,ct,m7,dst,s,y,x,block,True))
        staged=tmp/'ready';staged.mkdir();exists=tmp/'taken';exists.mkdir()
        refuse('atomic race against empty output',lambda:rc.commit_new(staged,exists))
        assert staged.exists() and exists.exists()
        link=tmp/'alias';link.symlink_to(unused,target_is_directory=True)
        refuse('dangling output link',lambda:rc.local(chart,ct,m7,link,s,y,x,block,True))
        refuse('missing exclusion during verification',lambda:rc.verify_output(chart,dst))
        refuse('feedback of pending chart',lambda:rc.read_inputs(dst/'candidate.tifxyz',None))
        def verify():return rc.verify_output(chart,dst,block)
        for name in ['filled.csv','filled_for_review.tif','review.html','REVIEW_ONLY.txt','candidate.tifxyz/meta.json','candidate.tifxyz/y.tif']:
            f=dst/name;old=f.read_bytes();f.write_bytes(old+b'bad')
            refuse('changed '+name,verify);f.write_bytes(old)
        f=dst/'review.json';old=f.read_bytes()
        for k,v in [('accepted',1),('selected','R26B'),('review_required',False),('serialization_verified',False),('hold','forced'),('caution','edited'),('validation_status','approved'),('status_label','Approved'),('schema',rc.LEGACY)]:
            rc.save(f,{**r,k:v})
            refuse('changed receipt '+k,verify);f.write_bytes(old)
        info=dst/'candidate.tifxyz/meta.json';original=info.read_bytes()
        rc.save(info,{**meta,'validation_status':'approved'})
        rc.save(f,{**r,'output':sf.rv.manifest(info.parent)})
        refuse('approval flag changed even with revised checksum',verify)
        info.write_bytes(original);f.write_bytes(old)
        # Recompute the channel checksum to exercise geometry equality independently.
        tx=dst/'candidate.tifxyz/x.tif';bits=tx.read_bytes();other=sf.rv.read_array(tx)
        row,col=np.argwhere(sf.rv.whole.positive(a))[0];other[row,col]+=1.
        Image.fromarray(other).save(tx);edited={**r,'output':sf.rv.manifest(tx.parent)}
        rc.save(f,edited)
        refuse('known point changed even after updating the file checksum',verify)
        tx.write_bytes(bits);f.write_bytes(old)
        assert verify()['verified'] and sf.rv.manifest(chart)==manifest and not unused.exists()
        assert not list(tmp.glob('.surface-review-*'))
        passed('source intact and temporary work removed')
    print('PASS',len(rows),'checks')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    run(parser.parse_args().cache)
