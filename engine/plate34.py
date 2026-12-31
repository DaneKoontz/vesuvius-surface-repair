"""Geometry-only competitors to test how much detail the measured rim can predict."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
def surface(g,m,lap=0.,prior=0.,mixed=2.,degree=2):
    h,w=m.shape
    def D(n,order):
        return sparse.csr_matrix(np.diff(np.eye(n),n=order,axis=0))
    blocks=[sparse.kron(D(h,degree),sparse.eye(w)),sparse.kron(sparse.eye(h),D(w,degree))]
    for k in range(1,degree):blocks.append(np.sqrt(mixed)*sparse.kron(D(h,k),D(w,degree-k)))
    if lap:
        blocks.extend([np.sqrt(lap)*sparse.kron(D(h,1),sparse.eye(w)),np.sqrt(lap)*sparse.kron(sparse.eye(h),D(w,1))])
    a=sparse.vstack(blocks,format='csr');u=a[:,m.ravel()]
    p=g.copy();q=a@g.reshape(-1,3)
    p[m]+=spsolve((u.T@u+prior*sparse.eye(u.shape[1])).tocsc(),-u.T@q)
    return p
