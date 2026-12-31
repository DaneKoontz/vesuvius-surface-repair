"""Run the unmodified guarded review on one or all registered gaps. Network access is opt-in."""
from pathlib import Path
import sys,os,json,hashlib,argparse,csv,subprocess,tempfile
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
from urllib.parse import urlsplit
def load(p):return json.loads(p.read_text())
def h(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(folder,t,fetch):
    file=folder/t['name'];url=urlsplit(t['url'])
    if (not file.resolve().is_relative_to(folder.resolve()) or file.is_symlink() or url.scheme!='https' or url.netloc!='vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com' or not 0<t['bytes']<=7500000):
        raise ValueError('unexpected source '+t['name'])
    if not file.exists():
        if not fetch:raise ValueError('Missing source '+t['name']+'. Review terms and rerun with --fetch to obtain registered public inputs.')
        file.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=file.parent)as d:
            a=Path(d)/'source'
            subprocess.run(['curl','-q','-fsS','--max-time','90','--retry','3','--max-filesize',str(t['bytes']),'--proto','=https',t['url'],'-o',str(a)],check=True)
            if h(a)!=t['sha256']:raise ValueError('download '+t['name'])
            os.link(a,file)
    if not file.is_file() or file.stat().st_size!=t['bytes']or h(file)!=t['sha256']:raise ValueError('changed '+t['name'])
