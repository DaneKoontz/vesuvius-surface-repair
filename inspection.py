"""Native CT inspection for a serialized preview. Only measured pixels are displayed."""
import base64, io, json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import sections20


def png(a):
    buf=io.BytesIO()
    Image.fromarray(a).save(buf,format="PNG",compress_level=4)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def window(a, ok):
    if not ok.any():return 0.,255.
    low,high=np.percentile(a[ok],[1,99.6])
    if high<=low:return 0.,255.
    return float(low),float(high)


def layer(a,ok,limits):
    low,high=limits
    v=np.clip((a.astype(float)-low)*245/(high-low)+5,5,250).round().astype('u1')
    return png(np.dstack([v,v,v,ok.astype('u1')*255]))


def axial(points, mask, ct, z):
    # Triangle intersections, native XY, pixel centers at i + 0.5. The source lines
    # exclude triangles having even one proposed vertex (including exact vertex hits).
    traces=sections20.segments(points,mask,z)
    affected=traces[:,:,3].max(1)>0
    path=traces[affected,:,:2].reshape(-1,2)
    if not len(path):path=points[mask][:,:2]
    center=(path.max(0)+path.min(0))/2
    extent=np.maximum([200,138],np.ptp(path,axis=0)+[64,60])
    full=ct.arr.shape[::-1];wh=np.minimum(full[:2],np.ceil(extent).astype(int))
    xy=np.clip(np.floor(center-wh/2).astype(int)-ct.lo[::-1][:2],0,np.array(full[:2])-wh)
    x,y=xy;w,h=wh;i=z-ct.lo[0]
    if not 0<=i<full[2]:return None
    sl=np.s_[i,y:y+h,x:x+w]
    ok=ct.present[sl]
    if not ok.any():return None
    raw=ct.arr[sl];lo=xy+ct.lo[::-1][:2]
    def lines(v):return (v[:,:,:2]-lo+.5).reshape(-1,4).round(3).tolist()
    levels=window(raw,ok)
    return dict(z=z,x=int(lo[0]),y=int(lo[1]),w=int(w),h=int(h),visible=int(ok.sum()),
                pixels=layer(raw,ok,levels),window=levels,source=lines(traces[~affected]),added=lines(traces[affected]))



def fallback(f):
    from html import escape
    from PIL import ImageDraw
    def picture(label,src):
        return '<figure><figcaption>'+label+'</figcaption><img alt="'+label+'" src="'+src+'"></figure>'
    def marked(src,lines):
        img=Image.open(io.BytesIO(base64.b64decode(src.split(",")[1]))).convert("RGBA")
        z=2
        img=img.resize((img.width*z,img.height*z),Image.Resampling.NEAREST)
        d=ImageDraw.Draw(img)
        for color,coords in lines:
            for ends in coords:
                d.line([round(x*z-.5) for x in ends],fill=color,width=2)
        return png(np.array(img))
    heading='PHerc. '+escape(str(f['s']))+' · '+escape(str(f['method']))+' · '+str(len(f['dots']))+' proposed points'
    body='<h1>'+heading+'</h1><p>Compare the original and proposed surface samples, then follow the sheet through the raw and marked CT slices. Gold marks the source and mint marks the proposal. Empty areas have no sample.</p>'
    if f['caution']:body+='<p class="warning">'+escape(f['caution'])+'</p>'
    body+='<div class="pair">'+picture("Original surface",f["input"])+picture("Proposed surface",f["proposal"])+'</div>'
    for cut in f['cuts']:
        level=' · z = '+str(cut['z'])
        img=marked(cut['pixels'],[('#ffd074',cut['source']),('#5af7c1',cut['added'])])
        body+='<div class="pair">'+picture('Native CT'+level,cut['pixels'])+picture('Surface traces'+level,img)+'</div>'
    return body+'<p>This proposal is unverified. Automated checks can assist review. Keep the source separate pending validation.</p>'

def build(path,grid,m,ct,record):
    # Source and preview use the exact same single-sample CT window, with no
    # extrapolated pixel at a missing corner. No neighboring intensity is painted in.
    h,w=(np.array(m.shape)-1)*20
    uv=(np.mgrid[:h,:w]+.5)/20
    def interp(v):return map_coordinates(v,uv,order=1,prefilter=False)
    loc=np.stack([interp(v) for v in np.moveaxis(grid,-1,0)],-1)
    inside=interp(m.astype(float))>0
    raw,ok=ct.sample(loc)
    limits=window(raw,ok)
    levels=sorted(set(int(z)for z in sections20.planes(grid,m)))
    cuts=[cut for z in levels if (cut:=axial(grid,m,ct,z)) is not None]
    if not cuts:raise ValueError("No measured native CT section for the review viewer.")
    r,c=record["origin"]
    dots=[dict(row=int(i+r-3),col=int(j+c-3),u=int(j*20),v=int(i*20),xyz=grid[i,j].tolist())for i,j in np.argwhere(m)]
    frame=dict(s=record["scroll"],method=record["selected"],acq=record["acquisition"],
               id=record["candidate_uuid"],origin=[r,c],caution=record["caution"],count=len(dots),known=record["known"],
               w=int(w),h=int(h),input=layer(raw,ok&~inside,limits),proposal=layer(raw,ok,limits),dots=dots,
               cuts=cuts,visible=int(ok.sum()),levels=levels,window=limits)
    t=Path(__file__).with_name("inspection.html").read_text(encoding="utf-8")
    body=json.dumps(frame,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    path.write_text(t.replace("/*DATA*/",body).replace("<!--STATIC-->",fallback(frame)),encoding="utf-8")
    return dict(surface_window=limits,measured_pixels=int(ok.sum()),total_pixels=int(w*h),
                slices=[{k:v for k,v in cut.items()if k not in ("pixels","added","source")}for cut in cuts])
