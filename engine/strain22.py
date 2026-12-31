"""Fit smooth tangential parameterization on a proposed physical surface. No data from inside the mask."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from facefit import dot,norm,unit
import mend,slide16,sheetfit
def glide(p,m,step=.1,scale=0,separate=True,mode='tangent',along=1.):
    h,w=m.shape;pos=np.arange(h*w).reshape(h,w)
    n=slide16.axes(p,scale)
    row=unit(np.gradient(p,axis=0));col=unit(np.cross(n,row))
    row=unit(np.cross(col,n))
    v=np.stack([row,col],axis=-1).reshape(-1,3,2)
    data=v[m.ravel()];M=len(data)
    U=sparse.bsr_matrix((data,np.arange(M),np.arange(M+1)),shape=(3*M,2*M)).tocsr()
    J=np.repeat(m.ravel(),3)
    terms=[]
    for k in range(2 if separate else 1):
        P=pos.swapaxes(0,k);mid=P[1:-1].ravel()
        a=np.stack([P[:-2].ravel(),mid,P[2:].ravel()],1)
        if not separate:
            mid=pos[1:-1,1:-1].ravel();a=mid[:,None]+[-w,-1,0,1,w]
        wts=np.array([1,-2,1] if separate else [1,1,-4,1,1])
        D=sparse.csr_matrix((np.tile(wts,len(a)),(np.repeat(np.arange(len(a)),len(wts)),a.ravel())),shape=(len(a),h*w))
        B=sparse.kron(D,sparse.eye(3),format='csr')
        if mode!='xyz':
            b=v[mid].swapaxes(1,2).copy()
            if mode=='parallel':b=b[:,k:k+1]
            if mode=='perp':b=b[:,1-k:2-k]
            A=sparse.bsr_matrix((b,np.arange(len(b)),np.arange(len(b)+1)),shape=(b.shape[1]*len(b),3*len(b)))
            B=A@B
        terms.append(B)
    L=sparse.vstack(terms,format='csr');F=L[:,J]@U
    rhs=-F.T@(L@(p-p[0,0]).ravel())
    sol=spsolve((F.T@F+step*sparse.eye(2*M)).tocsc(),rhs)
    q=p.copy();q[m]+=along*(U@sol).reshape(-1,3)
    return q
