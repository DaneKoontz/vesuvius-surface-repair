"""Measure directional contraction relative to observed flanks and relax the normal coordinate of a thin sheet."""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from facefit import norm,dot,unit
import sheetfit,slide16,mend
def compression(q,m):
    """Relative contraction of masked runs, one estimate per axis. Estimate lengths from intact parallel edges only."""
    grid=np.moveaxis(np.indices(m.shape),0,-1)
    values=[];field=[]
    for ax in [0,1]:
        a=m.swapaxes(0,ax)
        r=norm(np.diff(q,axis=ax)).swapaxes(0,ax)
        use=a[:-1]|a[1:]
        obs=r[~use]
        mid=grid.swapaxes(0,ax)[:-1]
        w=(1+cdist(mid[use],mid[~use],'sqeuclidean')/12)**-1.5
        step=np.median(obs)
        exp=(w@obs.clip(.85*step,1.15*step))/w.sum(-1)
        values.append(1.-float(r[use].mean()/exp.mean()))
        me=np.zeros_like(r);me[use]=1.-r[use]/exp
        den=np.zeros_like(r);den[use]=1
        def spread(x):
            z=np.zeros_like(a,dtype=float)
            z[1:]+=x;z[:-1]+=x
            return nd.gaussian_filter(z,2.)
        field.append((spread(me)/np.maximum(.01,spread(den))).swapaxes(0,ax))
    return np.array(values),np.maximum.reduce(field)
def curve(g,m,p,stiff=.02,bend=.10,tangent=.20,diag=.25,normal_scale=1.,rest_mode='neighbors'):
    """Find a smooth continuation whose XY and diagonal distances agree with grid distances on the rim.
    A separate tangential tether limits sliding against already registered fibers.
    """
    n=slide16.axes(g,normal_scale) if normal_scale else mend.normals(g)
    ids,E,ET,sc,B=sheetfit.matrices(*m.shape)
    if rest_mode=='neighbors':rest=slide16.boundary_lengths(E,g,sc,4.)
    else:rest=sc*(20 if rest_mode=='20' else sheetfit.spacing(g))
    k=np.where(sc==1,1.,diag)
    loc=p.reshape(-1,3).copy();loc-=loc[0].copy()
    active=m.ravel();nm=n[m]
    def objective(x):
        delta=x.reshape(-1,3)
        cur=loc.copy();cur[active]+=delta
        v=E@cur;d=norm(v)
        length=d-rest
        ln=B@cur
        normal=dot(delta,nm)[:,None]*nm
        penalty=stiff*normal+tangent*(delta-normal)
        cost=.5*(np.sum(k*length**2)+bend*np.sum(cur*ln)+np.sum(penalty*delta))
        grad=ET@((k*length/np.maximum(d,1e-9))[:,None]*v)+bend*ln
        return cost,(grad[active]+penalty).ravel()
    ans=minimize(objective,np.zeros(3*int(m.sum())),jac=True,method='L-BFGS-B',options=dict(maxiter=420,gtol=1e-5,ftol=1e-11))
    if not ans.success or not np.isfinite(ans.fun):raise ValueError('Continuation failed')
    q=p.copy();q[m]+=ans.x.reshape(-1,3)
    return q
