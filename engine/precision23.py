"""Learn local uncertainty using the visible portion of each patch. Keep outer observations fixed."""
from localdepth23 import *
def indexed(x,v,m,width=6.,radius=5.):
    mask=v&~m
    ii=np.argwhere(mask);jj=np.argwhere(m)
    W=(1+cdist(np.vstack([jj,ii]),ii,'sqeuclidean')/radius**2)**-1.5
    np.fill_diagonal(W[len(jj):],0);W/=W.sum(1,keepdims=True)
    h=np.arange(-8,9);u=np.arange(-9,10)
    w=np.exp(-.5*(u/width)**2);w/=w.sum()
    data=[]
    for k,q in enumerate(x):
        test=np.vstack([q[m],q[mask]])[:,18+h[:,None]+u];template=(W@q[mask])[:,18+u]
        test-=(test@w)[...,None];template-=(template@w)[:,None]
        floor=[4.,15.][k]
        def size(a):return np.sqrt((a*a)@w+floor**2)
        corr=(test*(template*w)[:,None,:]).sum(-1)/(size(template)[:,None]*size(test))
        data.append(corr)
    return np.array(data),W[:len(jj)]
def localag(a,m,rad):
    if rad==0:return a.copy()
    w=nd.gaussian_filter(m.astype(float),rad)[m]
    v=np.zeros((*m.shape,a.shape[-1]));v[m]=a
    return nd.gaussian_filter(v,(rad,rad,0))[m]/w[:,None]
def votes(b,m,atten=.5,temp=.14,width=3.,rad=.8):
    g=localag(b,m,rad);return profile22.posterior(g*atten+b*(1.-atten),temp,width)
def vectors(x,v,m):
    S,W=indexed(x,v,m);N=m.sum()
    b=S[:,:N];r=S[:,N:]
    # Leave out the visible anchor under test, learn the local mismatch distribution.
    mean=S.mean(0)
    noise=profile22.posterior(mean[N:])
    mu=W@noise;variance=(W@(noise**2)-mu**2).clip(.01)
    total=mean[:N];signal=profile22.posterior(total)
    base=profile22.smooth(signal,m,.75)
    return b,r,W,mu,variance,total,signal,base
