"""Local input helpers adapted from the project's Round 14 tool, with the same seed as Round 17."""
import sys,itertools,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
import facefit,mend,sheetfit,rim13,trees12,transport18 as tr
from facefit import S,dot,norm
from repair import LocalField
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read_array(path):
    with Image.open(path) as im:return np.asarray(im).copy()
def read_chart(source):
    meta=json.loads((source/'meta.json').read_text())
    a=np.stack([read_array(source/(c+'.tif')) for c in 'xyz'],-1)
    if a.ndim!=3 or a.dtype!=np.float32 or np.shape(meta['scale'])!=(2,) or not np.allclose(meta['scale'],[.05,.05]):raise ValueError('Need XYZ float32 chart at 20-voxel spacing')
    return a,meta
