"""Portable numeric trees, no code deserialization. Export tested on scikit-learn 1.8."""
import json
import numpy as np
from scipy.special import expit
from pathlib import Path
def export(model,path,training):
    if list(model.classes_)!=[False,True]:raise ValueError('Unexpected class labels')
    fields=('feature_idx','num_threshold','left','right','is_leaf','value')
    trees=[]
    for (p,) in model._predictors:
        a=p.nodes
        if a['is_categorical'].any():raise ValueError('Numeric splits only')
        trees.append(np.column_stack([a[k] for k in fields]).tolist())
    obj=dict(format='surface-ct-1',base=float(model._baseline_prediction.item()),features=int(model.n_features_in_),training=training,trees=trees)
    with Path(path).open('x') as f:json.dump(obj,f,allow_nan=False,separators=(',',':'))
class Trees:
    def __init__(self,path):
        p=Path(path)
        if p.stat().st_size>4_000_000:raise ValueError('Tree file too large')
        z=json.loads(p.read_text())
        self.training=z['training'];self.n_features_in_=z['features'];self.base=float(z['base'])
        if z['format']!='surface-ct-1' or z['features'] not in (46,53) or not np.isfinite(self.base) or not 1<=len(z['trees'])<=100:raise ValueError('Unexpected model format')
        self.trees=[]
        for tree in z['trees']:
            q=np.asarray(tree,float)
            if q.ndim!=2 or q.shape[1]!=6 or not 1<=len(q)<=31 or not np.isfinite(q).all():raise ValueError('Malformed tree')
            f,t,l,r,m,v=q.T
            if not np.isin(m,[0,1]).all() or not np.isin(f,np.arange(self.n_features_in_)).all():raise ValueError('Unexpected features')
            nodes=np.arange(len(q))
            for c in (l,r):
                if not np.isin(c,nodes).all() or not ((c>nodes)|(m==1)).all():raise ValueError('Invalid child')
            self.trees.append((f.astype(int),t,l.astype(int),r.astype(int),m.astype(bool),v))
    def predict_proba(self,x):
        if x.ndim!=2 or x.shape[1]!=self.n_features_in_ or not np.isfinite(x).all():raise ValueError('Need finite model inputs')
        j=np.arange(len(x));pred=np.full(len(x),self.base)
        for f,t,l,r,end,val in self.trees:
            i=np.zeros(len(x),int)
            for _ in range(5):
                i=np.where(end[i],i,np.where(x[j,f[i]]<=t[i],l[i],r[i]))
            if not end[i].all():raise ValueError('Too deep')
            pred+=val[i]
        p=expit(pred)
        return np.stack([1-p,p],axis=1)
