"""Local tifxyz patch repair. Writes a new directory. Does not edit its inputs."""
import argparse,sys,json,uuid,ctypes as ct,ctypes.util
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import mend

class LocalField:
    """Read a bounded subvolume from a local Zarr v2 level. Native ZYX, uint8."""
    def __init__(self,level,patch):
        level=Path(level);m=json.loads((level/'.zarray').read_text())
        self.shape=np.array(m['shape'],int);chunks=np.array(m['chunks'],int)
        sep=m.get('dimension_separator','.')
        valid=(m['zarr_format']==2 and m['order']=='C' and m['dtype']=='|u1'
               and not m['filters'] and chunks.shape==(3,) and self.shape.shape==(3,)
               and np.all((chunks>0)&(chunks<=512)) and sep in ['.','/'])
        if not valid:raise ValueError('Use native unfiltered Zarr v2 uint8 in ZYX order')
        codec=m['compressor']
        if codec is not None:
            if codec['id']!='blosc':raise ValueError('Only uncompressed and Blosc v1 are supported')
            lib=ct.CDLL(ctypes.util.find_library('blosc') or 'libblosc.so.1')
            lib.blosc_cbuffer_validate.argtypes=[ct.c_char_p,ct.c_size_t,ct.POINTER(ct.c_size_t)]
            lib.blosc_decompress_ctx.argtypes=[ct.c_char_p,ct.c_void_p,ct.c_size_t,ct.c_int]
        pts=patch.reshape(-1,3)[:,::-1]
        self.lo=np.maximum(np.floor(pts.min(0)).astype(int)-23,0)
        hi=np.minimum(np.ceil(pts.max(0)).astype(int)+24,self.shape)
        extent=hi-self.lo
        if np.any(extent<2) or np.any(extent>4096) or np.prod(extent)>450000000:
            raise ValueError('Check ZYX placement or use a smaller repair')
        self.arr=np.zeros(extent,'u1');self.present=np.zeros(extent,bool)
        start=self.lo//chunks;stop=(hi-1)//chunks
        for coord in np.ndindex(*(stop-start+1)):
            k=start+coord;p=level/sep.join(map(str,k))
            if not p.is_file():continue
            if p.stat().st_size>int(np.prod(chunks))+65536:raise ValueError('Oversized tile')
            b=p.read_bytes()
            if codec is None:
                a=np.frombuffer(b,'u1').reshape(chunks)
            else:
                size=ct.c_size_t();a=np.empty(chunks,'u1')
                if lib.blosc_cbuffer_validate(b,len(b),ct.byref(size))!=0 or size.value!=a.nbytes:raise ValueError('Blosc length')
                if lib.blosc_decompress_ctx(b,a.ctypes.data,a.nbytes,1)!=a.nbytes:raise ValueError('Blosc decode')
            origin=k*chunks;low=np.maximum(self.lo,origin);high=np.minimum(hi,origin+chunks)
            def take(x):return tuple(slice(int(a),int(b)) for a,b in zip(low-x,high-x))
            self.arr[take(self.lo)]=a[take(origin)];self.present[take(self.lo)]=True
        if not self.present.any():raise ValueError('No coverage. Verify the native array level and acquisition')
    def sample(self,xyz):
        p=xyz[...,::-1]-self.lo;idx=np.floor(p).astype(int)
        ok=np.all((idx>=0)&(idx+1<np.array(self.arr.shape)),axis=-1)
        idx=np.clip(idx,0,np.array(self.arr.shape)-2)
        if not self.present.all():
            for offset in np.ndindex(2,2,2):
                ok&=self.present[tuple(np.moveaxis(idx+offset,-1,0))]
        value=ndi.map_coordinates(self.arr,np.moveaxis(p,-1,0),order=1,output='f4',prefilter=False)
        return value,ok
