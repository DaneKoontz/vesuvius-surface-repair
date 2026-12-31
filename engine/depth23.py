"""Local depth correction in the proposed sheet frame. The chart rim alone supplies templates and calibration."""
from precision23 import indexed,profile22,np,nd
from facefit import norm,dot
import sheet22,mend
def offsets(p,m,x,v,features=False,variants=False):
    if not v[m].all() or (v&~m).sum()<8 or not np.isfinite(x[:,v]).all():raise ValueError('insufficient depth support')
    S,W=indexed(x,v,m);n=m.sum();a=mend.normals(p)
    turn=np.sqrt(nd.gaussian_filter(sum(norm(y)**2 for y in np.gradient(a,axis=(0,1))),1.5)[m])
    conf=np.clip(turn/.12,.25,1.)
    def estimate(src,width=3.,temp=.14):
        z=profile22.posterior(src,temp,width)
        return profile22.smooth(z[:n],m,.75),W@z[n:],z[:n],W@z[n:]**2
    def bounded(v):return np.clip(v,-4.,4.)
    z,mu,raw,e=estimate(S.mean(0))
    sh={'depth':bounded(.65*conf*(z-mu))}
    if variants:
        sh.update(probe=.5*z,bias=.5*(z-mu),bendgain=.65*conf*z)
        for k,s in zip(['rawct','m7'],S):
            q,b,_,_=estimate(s);sh[k]=bounded(.65*conf*(q-b))
    if not features:return sh
    # Signed (normal-reversal equivariant) residual features and scale interactions.
    terms=[]
    for s in [S.mean(0),*S]:
        q,b,u,r=estimate(s)
        h,j,_,_=estimate(s,5.)
        terms.extend([q-b,b,u-q,profile22.smooth(u,m,1.7)-q,h-j-(q-b)])
    J=np.stack(terms,axis=1)
    bend=dot(sum(np.gradient(np.gradient(p,axis=k),axis=k) for k in (0,1)),a)[m]
    # Use local shape and disagreement to vary the amount of shrinkage.
    H=np.stack([turn.clip(0,.24)/.12-1,np.sqrt(np.maximum(e-mu**2,0)).clip(0,2)-1,
        np.minimum(nd.distance_transform_edt(m)[m]/3,2)-1,np.abs(J[:,5]-J[:,10]).clip(0,3)/1.5-1],1)
    return sh,np.column_stack([J,bend.clip(-6,6)*.2,(H[:,:,None]*J[:,None,[0,5,10]]).reshape(n,-1)])
def refine(g,m,p,x,v,variants=False):
    sheet22.validate(g,m,p)
    shifts=offsets(p,m,x,v,variants=variants)
    u=mend.normals(p)[m];out={};bad={}
    for k,d in shifts.items():
        z=p.copy();z[m]+=u*d[:,None]
        try:out[k]=sheet22.protected(g,m,z)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:out[k]=p;bad[k]=str(exc) or 'invalid proposal'
    mag=norm((out['depth']-p)[m])
    return out,dict(used_rim=int((v&~m).sum()),missing_rim=int((~v&~m).sum()),mean_depth=float(mag.mean()),
                    max_depth=float(mag.max()),guard23=bad.get('depth',''),guarded=','.join(bad))
