"""Exact bounds on same-projection collisions. Run without -O. No LP solver."""
from pathlib import Path
import csv,time,hashlib
import numpy as np
from sklearn.datasets import load_digits
R=Path(__file__).resolve().parent
import sys
D=R.parent/'arrays' if len(sys.argv)<2 else Path(sys.argv[1])
P=R/'candidates'
S=1<<44
U=1<<44
PREC=10**7

def integral(a):
    """One exact power-of-two denominator for a floating-point array."""
    v=[float(x).as_integer_ratio() for x in a.ravel()]
    d=max(t[1] for t in v)
    b=np.array([i*(d//j) for i,j in v],dtype=object).reshape(a.shape)
    return b,d

def rownorm(M):return max(np.abs(M).sum(axis=1))
def up(n,d):return -((-n)//d)

class Fiber:
    def __init__(self,A):
        assert A.shape[0]==64 and A.dtype==np.float32
        self.M,scale=integral(A.T)
        # The pseudoinverse is a floating point proposal. Only the following
        # exact inequality is used. The proof tolerates a different proposal.
        H=np.rint(np.linalg.pinv(A.astype(float).T)*(1<<36)).astype(np.int64).astype(object)
        assert max(abs(H).ravel())<1<<55
        unit=scale*(1<<36)
        residual=rownorm(unit*np.eye(A.shape[1],dtype=object)-self.M@H)
        assert 2*residual<=unit
        self.num=2*rownorm(H)
        self.den=unit
    def correction(self,w):
        # The exact correction magnitude is in units of 1/S.
        q=np.max(abs(w.astype(object)@self.M.T),axis=1)
        return np.array([up(a*self.num,self.den) for a in q],dtype=object)

class Teacher:
    def __init__(self,file):
        with np.load(file) as tf:
            assert all(tf[k].dtype==np.float32 for k in tf)
            W,B=integral(tf['W']);b,Bb=integral(tf['b'])
            Q,Qd=integral(tf['Q']);V,Vd=integral(tf['V']);d,bd=integral(tf['d'])
        assert W.shape==(64,len(Q)) and Q.shape[1]==8 and V.shape==(len(Q),10)
        assert (S*B)%Bb==0 and (U*Vd)%bd==0
        self.W=W; self.b=b*(S*B//Bb)
        self.D=2*S*B
        self.Q=Q*np.array([self.D**(8-i) for i in range(8)],dtype=object)
        self.Qd=Qd
        self.V=V;self.d=d*(U*Vd//bd)
        self.scale=U*Vd
        # Bounds in units of 1/(U Vd): one activation rounding, plus
        # Lipschitz constant multiplied by (correction in units of 1/S).
        self.round=max(np.abs(V).sum(axis=0))
        L=max((np.abs(W).sum(axis=0)*np.abs(Q).sum(axis=1))@np.abs(V))
        self.lip_num=4*L*U
        self.lip_den=B*Qd*S
    def evaluate(self,X):
        T=X.astype(object)@self.W+self.b
        D2=self.D**2
        Qd=self.Qd
        out=np.empty_like(T)
        for j,(a,b,c,d,e,f,g,h) in enumerate(self.Q):
            out[:,j]=[(((((((h*x+g)*x+f)*x+e)*x+d)*x+c)*x+b)*x+a)*U//(Qd*(D2+x*x)**4) for x in T[:,j]]
        return out@self.V+self.d

def winners(y,e):
    a=np.sort(y,axis=1)
    return np.where(a[:,-1]-a[:,-2]>2*e,np.argmax(y,axis=1),-1)

def main():
    if not __debug__:raise RuntimeError('Assertions required')
    images=load_digits().data
    assert np.array_equal(images,images.astype('u1'))
    assert hashlib.sha256(images.astype('u1').tobytes()).hexdigest()=='8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3'
    ids=np.load(D/'indices.npz')['test']
    assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()=='f277a79f176b517ef617f34655f0eec4b6cfb26df962f6806fd100a60dc0ff58'
    X=images[ids].astype('int64')*(S//16)
    rows=[];pairs=[];t0=time.time()
    for file in sorted(D.glob('base*.npz')):
        T=Teacher(file)
        Y=T.evaluate(X)
        origin=winners(Y,T.round)
        assert min(origin)>=0
        topA=np.load(D/f'{file.stem}_r24.npy')
        # A witness at a higher nested rank works at every lower rank.
        best=np.zeros(len(X),int)
        alt=np.full(len(X),-1,int)
        for r in (24,16,8):
            A=np.load(D/f'{file.stem}_r{r}.npy')
            assert A.shape==(64,r) and np.array_equal(A,topA[:,:r])
            F=Fiber(A)
            with np.load(P/f'{file.stem}_r{r}.npz') as z:
                i,y=z['i'],z['y']
            assert i.dtype==y.dtype==np.int64 and y.shape==(len(i),64)
            assert np.array_equal(i,np.arange(len(X)))
            assert ((y>=0)&(y<=S)).all()
            corr=F.correction(y-X[i])
            assert (np.minimum(y,S-y).min(axis=1)>=corr).all()
            e=T.round+up(corr*T.lip_num,T.lip_den)
            z=T.evaluate(y)
            h=winners(z,e)
            gap=np.max(abs(z-Y[i]),axis=1)-e-T.round
            bound=np.maximum(0,gap*PREC//(2*T.scale))
            best[i]=np.maximum(best[i],bound)
            changed=(h!=origin[i])&(h>=0)
            alt[i[changed]]=h[changed]
            for j in range(len(X)):
                pairs.append([file.stem,r,j,ids[j],origin[j],alt[j],best[j]])
            rows.append([file.stem,r,len(i),int(min(best)),int(sum(best>PREC//10)),int(sum(alt>=0))])
        print(file.stem,rows[-3:],round(time.time()-t0,2),flush=True)
    assert len(rows)==60
    for r in (8,16,24):
        a=[z for z in rows if z[1]==r]
        assert sum(z[4] for z in a)==7200
        print('rank, minimum lower bound, above 0.10, class changes',r,min(z[3] for z in a)/PREC,sum(z[4] for z in a),sum(z[5] for z in a))
    destination=Path(sys.argv[2]) if len(sys.argv)>2 else R
    destination.mkdir(exist_ok=True,parents=True)
    for name,header,data in [('summary','model rank candidates min_e7 above_010 conflicts',rows),('pairs','model rank test_index digits_index origin alternative lower_e7',pairs)]:
        with (destination/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(header.split());w.writerows(data)
if __name__=='__main__':main()
