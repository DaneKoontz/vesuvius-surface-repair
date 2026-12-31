"""Assess whether local changes in surface spacing predict tangential displacements."""
import numpy as np
from clues26 import norm,dot,unit,nd,smooth
import mend
def geometry(b,q,base,family):
    m=b['mask'];n=mend.normals(q)[m]
    def tangent(v):
        return v-dot(v,n)[:,None]*n
    def strain(a):
        # Resolve relative compression of the two incident edges into their spatial directions.
        yy,xx=np.where(m);directions=[(1,0),(0,1),(1,1),(-1,1)]
        terms=[]
        for i,j in directions:
            plus=a[yy+i,xx+j]-a[m];minus=a[m]-a[yy-i,xx-j]
            bend=plus-minus
            terms.append((tangent(bend),tangent(unit(plus+minus)*(norm(plus)-norm(minus))[:,None])))
        return [terms[a][k]+terms[a+1][k] for k in [0,1] for a in [0,2]]
    local=[tangent((b[k]-q)[m]) for k in ['bending','native','fusion','detector','round19']]
    core=strain(base)+strain(b['bending'])+strain(b['fusion'])
    # Known shoulder mistakes are available to the method.
    from scipy.spatial.distance import cdist
    e=b['edge'];w=(1+cdist(np.argwhere(m),np.argwhere(e),'sqeuclidean')/9.)**-1.5
    w=w/w.sum(1,keepdims=True)
    edge=[tangent(w@(b['bending']-b['edge_'+k])[e])for k in ['bending','native','fusion']]
    blocks=core+local+edge
    if family=='core':blocks=core
    v=np.stack(blocks,1)
    z=[v,smooth(v,m,1.)]
    if family=='long':z.append(smooth(v,m,2.))
    return np.concatenate(z,axis=1)
def fit(x,y,w,penalty):
    w=w/w.sum();S=np.sqrt(w@(x*x).sum(-1)).clip(.02)
    M=x/S[None,:,None]
    M=M/np.maximum(1.,norm(M)/4.)[:,:,None]
    A=M.transpose(0,2,1).reshape(-1,len(S));beta=np.zeros(len(S))
    for i in range(10):
        Z=A.T*np.repeat(w/np.hypot(1.,norm((A@beta).reshape(-1,3)-y)),3)
        beta=np.linalg.solve(Z@A+penalty*np.eye(len(S)),Z@y.ravel())
    return dict(coef=beta.tolist(),scale=S.tolist(),penalty=penalty)
def predict(x,n,model):
    v=x/np.array(model['scale'])[None,:,None]
    a=np.einsum('nkj,k->nj',v/np.maximum(1.,norm(v)/4.)[:,:,None],model['coef'])
    return a-dot(a,n)[:,None]*n
