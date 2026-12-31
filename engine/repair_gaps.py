"""Review enclosed missing components or export a separate XYZ chart. Inputs are read-only."""
from local19 import *
import whole19 as whole,irregular19 as irr
from surface19 import contacts
import argparse,uuid,csv,tempfile
def save_chart(dst,a,meta):
    dst.mkdir()
    good=a[whole.positive(a)]
    data=dict(format='tifxyz',type='seg',name=dst.name,uuid=str(uuid.uuid4()),scale=meta['scale'],
              bbox=[good.min(0).tolist(),good.max(0).tolist()])
    for v,k in zip(np.moveaxis(a,-1,0),'xyz'):Image.fromarray(v).save(dst/(k+'.tif'))
    (dst/'meta.json').write_text(json.dumps(data,indent=2)+'\n')
    saved,_=read_chart(dst)
    if not np.array_equal(saved,a,equal_nan=True):raise ValueError('Readback mismatch')
