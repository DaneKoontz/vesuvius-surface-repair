"""One experimental review at a time. No source writes, automatic merges, or network by default."""
import argparse,os,sys,tempfile,shutil,csv,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent
D=R/'examples'
sys.path.insert(0,str(R/'engine'))
from engine34 import rv,np,check,register,run,digest,fields,locate
from reproduce import prepare
def read(p):return json.loads(p.read_text())
def scout(chart,blocked):
    check(not any(p.name.lower().startswith(('mask.','mask_'))for p in chart.iterdir()),'unresolved mask')
    a=rv.read_chart(chart)[0];block=rv.read_array(blocked)!=0 if blocked else np.zeros(a.shape[:2],bool)
    check(block.shape==a.shape[:2] and block.size<=2000000,'chart dimensions')
    w=csv.writer(sys.stdout);w.writerow(['row','column','size','height','width','geometry_only'])
    for t,sl in rv.whole.components(a,block):
        if not 12<=t['n']<=146:continue
        try:
            if t['n']<92:locate(a,t['row'],t['column'],block)
            else:
                sl0,g0,m0=rv.select(a,t['row'],t['column'],block)
                y,x=sl0[0].start-1,sl0[1].start-1;j,i=sl0[0].stop+1,sl0[1].stop+1
                check(min(y,x,len(a)-j,a.shape[1]-i)>=0 and not block[y:j,x:i].any(),'need three clear rings')
                check(np.array_equal(rv.irr.initialize(a[y:j,x:i])[1],np.pad(m0,1)),'third rim interrupted')
            reason='eligible for scan check'
        except ValueError as e:reason=str(e)
        w.writerow([t[k]for k in ('row','column','n','height','width')]+[reason])
EXAMPLES = ('N012','H13','F002','F003','F020','F061','N033')
def example_files(u):
    if u=='H13':
        p=R/'H13.json'
        check(rv.digest(p)=='73324e4ae86545ca89efb9479dfeea2d8d0f5a548be045767a6d9f72a02af6ae','Changed large example manifest.')
        return read(p)
    p=D/'sources.json'
    check(rv.digest(p)=='d43b767fd18cd15cc3858175fa19f4e872670ee3a91bf091eb5214d3a4705099','Changed example manifest.')
    entry=read(p).get(u)
    check(entry and entry['case']['kind']=='real' and u[0] in 'FN','Only registered natural examples can request review copies.')
    return entry

def paths(u,cache,dst):
    t=example_files(u)['case']
    if u=='H13':
        chart,ct,m7=[cache/t[k] for k in ['chart','ct','m7']]
    else:
        chart=cache/'charts'/(t['key']+'.tifxyz')
        base=cache/'fields'/t['s']
        ct,m7=base/'ct',base/'m7'
    return chart,ct,m7,dst,t['s'],int(t['row']),int(t['column'])

def example(u,cache,dst,fetch):
    import review_copy as client
    client.unused(dst,[cache])
    check(not cache.is_symlink(),'Use a separate, ordinary directory as an example cache.')
    files=example_files(u)['files']
    print(f"{u} · {len(files)} registered files · {sum(f['bytes'] for f in files)/1e6:.1f} MB including cache hits",file=sys.stderr)
    cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(8)as pool:
        list(pool.map(lambda f:prepare(cache,f,fetch),files))
    # Resolve the same chart, CT and detector paths that a local user supplies.
    return client.local(*paths(u,cache,dst),make_copy=True,example=u)

def main():
    check(__debug__,'Run without Python optimization.')
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
        epilog='Start with --example N012 --cache data --out first-review --fetch after reading the data terms. Use --chart DIR to list gap origins.')
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--chart',type=Path,help='input tifxyz directory, at native scale')
    modes.add_argument('--example',choices=EXAMPLES,help='run the local workflow, including a review copy when cleared')
    ap.add_argument('--plan',action='store_true',help='show an offline tile inventory with --chart --scroll --row --column and optional --ct --m7')
    ap.add_argument('--verify',type=Path,metavar='REVIEW_DIR',help='compare a review folder against --chart and the original --blocked if used')
    ap.add_argument('--cache',type=Path,default=Path('data'),help='registered example files only')
    ap.add_argument('--out',type=Path,help='a new, separate output directory')
    ap.add_argument('--fetch',action='store_true',help='permit retrieval of hash-pinned public example inputs')
    ap.add_argument('--make-copy',action='store_true',help='request a separate, unapproved review chart if all checks pass')
    ap.add_argument('--blocked',type=Path,help='same-grid TIFF, nonzero indicates protected positions')
    ap.add_argument('--scroll',choices=('0814','1203','1447','0500P2'))
    ap.add_argument('--ct',type=Path,help='native CT level-0 directory')
    ap.add_argument('--m7',type=Path,help='matching M7 level-0 directory')
    ap.add_argument('--row',type=int,help='zero-based row of the gap bounding box')
    ap.add_argument('--column',type=int,help='zero-based column of the gap bounding box')
    a=ap.parse_args()
    local=(a.row,a.column,a.ct,a.m7,a.scroll)
    if not a.chart:
        check(not a.plan and a.blocked is None and a.verify is None and all(x is None for x in local),'Local inputs and --verify require --chart.')
    if a.chart:
        import review_copy as client
        check(not a.fetch,'Local charts are offline. Specify local --ct and --m7 paths.')
        if a.plan:
            check(not (a.verify or a.make_copy or a.out) and all(z is not None for z in (a.scroll,a.row,a.column)) and (a.ct is None)==(a.m7 is None),
                  'Use --plan --chart --row --column --scroll, optionally with both --ct and --m7.')
            r=client.plan(a.chart,a.blocked,a.scroll,a.row,a.column,a.ct,a.m7)
        elif a.verify:
            check(not a.make_copy and not a.out and all(v is None for v in local),'Verify with --chart, --verify and the original --blocked if used.')
            r=client.verify_output(a.chart,a.verify,a.blocked)
        elif not a.make_copy and all(x is None for x in (*local,a.out)):
            client.read_inputs(a.chart,a.blocked)
            return scout(a.chart,a.blocked)
        else:
            check(all(x is not None for x in (*local,a.out)),'Supply --row --column --scroll --ct --m7 --out together.')
            r=client.local(a.chart,a.ct,a.m7,a.out,a.scroll,a.row,a.column,a.blocked,a.make_copy)
    else:
        check(a.out is not None,'Provide an unused --out directory.')
        r=example(a.example,a.cache,a.out,a.fetch)
    if a.out:
        if r.get('exported'):
            print(f"Proposed surface — pending validation. Open {a.out/'review.html'} locally. No points approved.",file=sys.stderr)
        else:print('Report only.',r.get('hold') or 'No proposed points written.',file=sys.stderr)
        if r.get('caution'):print(r['caution'],file=sys.stderr)
    print(json.dumps(r,indent=2))

if __name__=='__main__':
    import subprocess
    try:main()
    except (ValueError,OSError,KeyError,TypeError,RuntimeError,AttributeError,OverflowError,IndexError,subprocess.SubprocessError)as e:
        print('Stopped safely.',str(e),file=sys.stderr)
        raise SystemExit(2)
