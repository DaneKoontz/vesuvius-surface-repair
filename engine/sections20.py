"""Slice a triangular chart at the native integer z of an XY scan. No model scores enter these cuts."""
import numpy as np
from scipy.spatial import cKDTree
def planes(g,m):
    return np.rint(np.quantile(g[...,2][m],[.20,.35,.50,.65,.80])).astype(int)
def segments(q,m,z):
    # Triangle edges AB/BC/CA use the same half-open z crossing rule even at exact vertices.
    g=np.concatenate((q,m[...,None].astype(float)),axis=-1)
    a,b,c,d=(x.reshape(-1,4) for x in (g[:-1,:-1],g[1:,:-1],g[:-1,1:],g[1:,1:]))
    faces=np.concatenate((np.stack((a,b,c),1),np.stack((d,c,b),1)))
    other=np.roll(faces,1,axis=1)
    selected=(faces[:,:,2]>z)!=(other[:,:,2]>z)
    i,j=faces[selected],other[selected]
    pts=i+(j-i)*((z-i[:,2])/(j[:,2]-i[:,2]))[:,None]
    lines=pts.reshape(-1,2,4)
    return lines[np.linalg.norm(lines[:,1,:2]-lines[:,0,:2],axis=1)>1.e-6]
def samples(lines,step=1.5):
    if not len(lines):return np.empty((0,4)),np.empty((0,2))
    direction=lines[:,1,:2]-lines[:,0,:2]
    length=np.linalg.norm(direction,axis=1)
    counts=np.ceil(length/step).astype(int)
    i=np.repeat(np.arange(len(counts)),counts)
    alpha=(np.arange(len(i))-(np.cumsum(counts)-counts)[i]+.5)/counts[i]
    pts=lines[i,0]+alpha[:,None]*(lines[i,1]-lines[i,0])
    normal=(np.stack([direction[:,1],-direction[:,0]],1)/length[:,None])[i]
    return pts,normal
def xy_dist(pts,lines):
    # Exact closest point on any segment. XY, not nearest vertex.
    if len(lines)==0:raise ValueError('missing reference section')
    vec=lines[:,1,:2]-lines[:,0,:2]
    diff=pts[:,None,:2]-lines[None,:,0,:2]
    t=np.clip((diff*vec).sum(-1)/(vec*vec).sum(-1),0,1)
    return np.linalg.norm(diff-t[...,None]*vec,axis=2).min(-1)
def panel(ct,g,q,m,path,name,z,focus=True):
    """Private scientific review plot. Draw the same native data before and after overlay."""
    from matplotlib.figure import Figure
    from matplotlib.collections import LineCollection
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    lines=segments(q,m,z);seed=segments(g,m,z)
    pts=lines[lines[:,:,3].max(1)>.01,:,:2]
    if not len(pts):raise ValueError('No cut in gap')
    lo=np.floor(pts.min((0,1))).astype(int)-44
    hi=np.ceil(pts.max((0,1))).astype(int)+45
    size=hi-lo
    center=(hi+lo)//2
    wh=np.maximum(size,np.array([170,112]));lo=center-wh//2;hi=lo+wh
    if np.prod(wh)>2_000_000:raise ValueError('Review window too large')
    x,y=np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
    vals,ok=ct.sample(np.stack((x,y,x*0+z),-1));vals[~ok]=np.nan
    if not np.isfinite(vals).any():raise ValueError('No native data')
    ratio=wh[1]/wh[0];fig=Figure(figsize=(12,min(9,max(3.7,5.9*ratio+1))),dpi=124,facecolor='#0b1926')
    FigureCanvasAgg(fig)
    for j in [1,2]:
        ax=fig.add_subplot(1,2,j);ax.set_facecolor('#43334a')
        ax.imshow(vals,extent=(lo[0]-.5,hi[0]-.5,hi[1]-.5,lo[1]-.5),cmap='gray',interpolation='nearest',vmin=60,vmax=159)
        if j==2:
            ax.add_collection(LineCollection(seed[seed[:,:,3].max(1)>0,:,:2],colors='#ffce73',linestyles=(0,(3,2)),linewidths=1.25))
            for unknown,color in [(False,'#94bffb'),(True,'#13f7be')]:
                part=lines[(lines[:,:,3].max(1)>0)==unknown]
                ax.add_collection(LineCollection(part[:,:,:2],colors=color,linewidths=1.25))
        ax.tick_params(labelsize=8,colors='#cfe0e6',length=2)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title((name+'   /   CT   ·   z = '+str(z)) if j==1 else 'Blue   known      Amber   bending      Mint   repair',loc='left',fontsize=10,color='#edf6f8',pad=9)
        ax.set_xlim(lo[0]-.5,hi[0]-.5);ax.set_ylim(hi[1]-.5,lo[1]-.5)
        ax.set_aspect('equal')
    fig.tight_layout(pad=.95)
    fig.savefig(path,bbox_inches='tight',pad_inches=.14)
    return float(ok.mean())
