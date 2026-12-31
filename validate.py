'Check this source distribution offline.'
import argparse,ctypes.util,hashlib,importlib.metadata,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check(test,msg):
    if not test:raise ValueError(msg)

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def doctor():
    check(__debug__,'Python optimization is unsupported')
    files=(ROOT/'SHA256SUMS').read_text().splitlines()
    for r in files:
        h,k=r.split('  ',1);p=ROOT/k
        check(p.resolve().is_relative_to(ROOT)and p.is_file()and not p.is_symlink()and sha(p)==h,'changed or missing kit file '+k)
    print(len(files),'kit files match the supplied checksums. An integrity check does not authenticate the author.')
    print(sys.version.split()[0],sys.platform)
    needs=[]
    for req in (ROOT/'requirements.txt').read_text().splitlines():
        if '=='not in req:continue
        name,want=req.split('==')
        try:have=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:have='missing'
        print(f'{name} {have}   tested {want}')
        if have!=want:needs.append(name)
    lib=ctypes.util.find_library('blosc');print('C-Blosc',lib or 'missing','• curl',shutil.which('curl')or'unavailable for --fetch')
    check(lib and not needs,'use the tested dependencies in README.md')
    import surface
    print('Engine imported. No downloads.')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--doctor',action='store_true',help='Check dependencies and file digests.')
    parsed=parser.parse_args()
    if parsed.doctor:
        doctor()
    else:
        from score import main
        main()
