"""Fit a 10-score affine approximation on the original 1,077 training inputs."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
root=Path(__file__).resolve().parent
def images():
    x=load_digits().data/16
    with np.load(root/'arrays/indices.npz') as d:
        fit,va,te=(d[k] for k in ('fit','validation','test'))
    assert np.array_equal(np.sort(np.r_[fit,va,te]),np.arange(len(x)))
    return x,fit,va,te
def teacher(x,f):
    w,b,q,v,d=[f[k].astype(float) for k in ('W','b','Q','V','d')]
    t=(x@w+b)/2
    return np.polynomial.polynomial.polyval(t,q.T,tensor=False)/(1+t*t)**4 @ v+d
def fit(x,y):
    a=np.c_[x,np.ones(len(x))]
    y=y-y.mean(axis=1,keepdims=True)
    w=np.linalg.solve(a.T@a+1.0*np.eye(65),a.T@y)
    return np.rint(w*1024).astype(np.int32)
if __name__=='__main__':
    x,tr,val,te=images()
    out=root/'linear';out.mkdir(exist_ok=True)
    for f in sorted((root/'arrays').glob('base*.npz')):
        with np.load(f) as m:y=teacher(x[tr],m)
        w=fit(x[tr],y)
        print(f.stem,abs(w).max()/1024,abs(w).sum(0).max()/1024)
        np.save(out/(f.stem+'.npy'),w)
