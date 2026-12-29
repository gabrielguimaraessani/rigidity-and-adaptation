"""Offline certification and constant-sized key lookup for known Digits cells."""
from pathlib import Path
import argparse,hashlib,csv,time
import numpy as np
from sklearn.datasets import load_digits
from math import comb,isqrt
HERE=Path(__file__).resolve().parent
DEN=(16,32,64,128)
MESH=32
PAD=1e-5

def scaled(x,k):
    a=x*(1<<k)
    y=a.astype(np.int64)
    assert np.array_equal(y,a)
    return y

def curvature(q):
    # If f=P/(1+t^2)^m, multiply f' by (1+t^2)^(m+1).
    a=scaled(q,38)
    for power in [8,10]:
        m=np.zeros((len(a),a.shape[1]+1),dtype=np.int64)
        for k in range(a.shape[1]):
            if k:m[:,k-1]+=k*a[:,k]
            m[:,k+1]+=(k-power)*a[:,k]
        a=m
    # |t|^k/(1+t^2)^6 <= 1/sqrt(C(12,k)).
    d=np.array([isqrt(comb(12,k)) for k in range(10)],dtype=np.int64)
    m=((abs(a)+d-1)//d).sum(axis=1)
    m=(m+2**38-1)//(2**38)
    assert m.max()<=7690
    return m.astype(float)

def activation(t,q):
    y=q[None,:,7]
    for k in range(6,-1,-1):y=y*t+q[None,:,k]
    a=1+t*t;a=a*a
    return y/(a*a)

def certify(file,X,den):
    with np.load(file) as z:
        assert all(z[k].dtype==np.float32 for k in z)
        w,b,q,v,d=[z[k].astype(float) for k in ('W','b','Q','V','d')]
    w*=.5;b*=.5
    n=len(q)
    assert w.shape==(64,n) and q.shape==(n,8) and v.shape==(n,10) and n<=128
    assert np.max(abs(w))<=2 and np.max(abs(b))<=1 and np.max(abs(q))<=12
    assert np.max(abs(v))<=4 and np.max(abs(d))<=4
    scaled(v,37);scaled(d,37)
    A,B=scaled(w,44),scaled(b,44)
    M=curvature(q)
    label=[];bounds=[]
    for first in range(0,len(X),96):
        x=X[first:first+96]*16 # integers in units of 1/256
        l=np.maximum(0,x-256//den);h=np.minimum(256,x+256//den)
        assert np.all((h+l)%2==0)
        m=(l+h)//2;delta=(h-l)//2
        z_int=m@A+256*B;r_int=delta@abs(A)
        assert np.max(abs(z_int)+r_int)<=8*2**52 and r_int.min()>0
        z=z_int/2.**52;r=r_int/2.**52
        # Secants are candidates, never assumed to have any particular accuracy.
        slope=(activation(z+r,q)-activation(z-r,q))/(2*r)
        slope=np.rint(slope*2**19)/2**19
        assert np.max(abs(slope))<=16
        y=activation(z,q)@v+d
        win=y.argmax(axis=1)
        low=np.full_like(z,np.inf);high=-low
        for j in range(MESH+1):
            g=(2*j/MESH-1)*r
            u=activation(z+g,q)-slope*g
            low=np.minimum(low,u);high=np.maximum(high,u)
        padding=(M*r*r)/(2*MESH*MESH)
        low-=padding;high+=padding
        assert np.max(abs(low))<=512 and np.max(abs(high))<=512
        coeff=(v[:,win].T[:,:,None]-v[None,:,:])
        constant=np.sum(np.minimum(coeff*low[:,:,None],coeff*high[:,:,None]),axis=1)+d[win,None]-d
        grad=np.einsum('ij,bjk->bik',w,coeff*slope[:,:,None],optimize=False)
        gap=constant-(np.abs(grad)*(delta[:,:,None]/256.)).sum(axis=1)
        gap[np.arange(len(win)),win]=np.inf
        label.extend(win);bounds.extend(gap.min(axis=1)-PAD)
    return np.array(label),np.array(bounds)

def polar(Q):
    W=scaled(Q,38)
    for m in [8,10,12]:
        k=W.shape[1]
        a=np.zeros((len(Q),k+1),dtype='int64')
        for j in range(k):
            if j:a[:,j-1]+=W[:,j]*j
            a[:,j+1]+=W[:,j]*(j-m)
        if m==8:dp=a/2.**38
        W=a
    d=np.array([isqrt(comb(14,k)) for k in range(W.shape[1])],dtype=np.int64)
    b=((abs(W)+d-1)//d).sum(axis=1)
    M3=((b+2**38-1)//(2**38)).astype(float)
    assert M3.max()<=92170
    return dp,M3
def derivatives(Z,dp):
    s=dp[None,:,8]
    for i in range(7,-1,-1):s=s*Z+dp[None,:,i]
    g=1+Z*Z;g2=g*g
    return s/((g2*g2)*g)
def refine(file,X,den,steps=18):
    with np.load(file) as z:w,b,q,v,d=[z[k].astype(float) for k in ('W','b','Q','V','d')]
    w/=2;b/=2
    dp,M3=polar(q)
    A,B=scaled(w,44),scaled(b,44)
    x=X*16
    z=(x@A+256*B)/2.**52
    y=activation(z,q)@v+d
    k=y.argmax(axis=1)
    # Bounds on one recurrent worst-score competitor, all classes evaluated.
    l=np.maximum(0,x-256//den);h=np.minimum(256,x+256//den)
    cert=np.ones(len(X),dtype=bool)
    failed=np.zeros(len(X),dtype=bool)
    corner={}
    for rival in range(10):
        ix=np.flatnonzero(k!=rival)
        if not len(ix):continue
        low=l[ix];high=h[ix]
        for it in range(steps):
            m=(low+high)//2;t=(high-low)//2
            Z=m@A+256*B;R=t@abs(A)
            assert (abs(Z)+R<=8*2**52).all() and np.max(R)<=2**52
            z=Z/2.**52;r=R/2.**52
            vs=v[:,k[ix]].T-v[:,rival]
            c=np.sum(activation(z,q)*vs,axis=1)+d[k[ix]]-d[rival]
            bad=c < -1e-5
            for i in np.flatnonzero(bad):
                failed[ix[i]]=True
                corner[ix[i]]=m[i]
            der=derivatives(z,dp)
            C=curvature(q)
            bound=c-(abs((der*vs)@w.T)*t/256.).sum(axis=1)-(.5*C*r*r*abs(vs)).sum(axis=1)
            leave=bad|(bound>1e-5)
            if leave.all():break
            ix=ix[~leave];low=low[~leave];high=high[~leave];z=z[~leave];r=r[~leave];vs=vs[~leave]
            if it==steps-1:
                cert[ix]=False;break
            if not len(ix):break
            N=64
            gd=derivatives((z[:,None,:]+r[:,None,:]*np.linspace(-1,1,N+1)[None,:,None]).reshape(-1,len(q)),dp).reshape(len(z),N+1,len(q))
            err=.5*M3*r*r/(N*N)
            a=gd.min(axis=1)-err;b=gd.max(axis=1)+err
            center=((a+b)*.5*vs)@w.T
            width=((b-a)*.5*abs(vs))@abs(w.T)
            high[center-width>1e-5]=low[center-width>1e-5]
            low[center+width< -1e-5]=high[center+width< -1e-5]
    return k,cert&~failed,failed,corner

def pixkey(x):
    # Canonical 40-byte little endian base-32 integer key for 64 pixels.
    n=0
    for a in x:n=(n<<5)|int(a)
    return n.to_bytes(40,'little')

def lookup(x,table,j):
    # Input must already be a length-64 array of binary64 real values.
    if x.shape!=(64,) or x.dtype!=np.float64 or not np.all((0<=x)&(x<=1)):return None
    keys=np.rint(x*16).astype('int64')
    record=table.get(pixkey(keys))
    if record is None:return None
    code=record[j]
    if code==255:return None
    # All endpoints exactly representable in binary64.
    t=keys/16.
    eps=1./DEN[code//10]
    return code%10 if np.all((t-eps<=x)&(x<=t+eps)) else None

def read_table(file):
    a=Path(file).read_bytes()
    assert len(a)%60==0
    return {a[i:i+40]:a[i+40:i+60] for i in range(0,len(a),60)}

def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('arrays',type=Path,nargs='?',default=HERE.parent/'arrays')
    parser.add_argument('--out',type=Path,default=HERE)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    images=load_digits().data
    X=images.astype(np.int64)
    assert X.shape==(1797,64) and np.array_equal(X,images) and X.max()<=16 and X.min()>=0
    assert hashlib.sha256(images.astype('u1').tobytes()).hexdigest()=='8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3'
    test=np.load(opt.arrays/'indices.npz')['test']
    assert hashlib.sha256(test.astype('<i8').tobytes()).hexdigest()=='f277a79f176b517ef617f34655f0eec4b6cfb26df962f6806fd100a60dc0ff58'
    names=sorted(opt.arrays.glob('base_*.npz'))
    assert len(names)==20
    cache=np.full((len(X),len(names)),255,dtype='uint8')
    rows=[];start=time.time();status=[];witness=[]
    for j,f in enumerate(names):
        for a,den in enumerate(DEN):
            y,gap=certify(f,X,den)
            direct=gap>0
            valid=direct.copy()
            changed=np.zeros(len(X),dtype=bool)
            if den in (64,128):
                ids=np.flatnonzero(~direct)
                if len(ids):
                    k,cert,bad,corn=refine(f,X[ids],den)
                    y[ids[cert]]=k[cert]
                    valid[ids[cert]]=True
                    with np.load(f) as tf:w,b,q,v,d=[tf[a].astype(float) for a in ('W','b','Q','V','d')]
                    for idx,point in corn.items():
                        i=ids[idx]
                        assert np.all((point>=0)&(point<=256)&(abs(point-X[i]*16)<=256//den))
                        pair=np.stack([X[i]/16.,point/256.])
                        scores=activation((pair@w+b)/2,q)@v+d
                        top=np.sort(scores,axis=1)
                        labels=scores.argmax(axis=1)
                        if labels[0]!=labels[1] and np.all(top[:,-1]-top[:,-2]>PAD):
                            changed[i]=True
                            witness.append([f.stem,den,i,*labels,*point])

            already=cache[:,j]!=255
            assert (cache[already&valid,j]%10==y[already&valid]).all()
            take=valid&~already
            cache[take,j]=10*a+y[take]
            hit=cache[:,j]!=255
            assert not (hit&changed).any()
            rows.append([j,f.stem,den,int(hit.sum()),int(hit[test].sum()),int(direct.sum()),int(direct[test].sum()),int(changed.sum()),int(changed[test].sum())])
            for pos,i in enumerate(test):
                status.append([f.stem,den,pos,i,int(hit[i]),int(cache[i,j]%10) if hit[i] else -1,int(changed[i])])

        print(f.stem,[r[3:5] for r in rows[-4:]],round(time.time()-start,2),flush=True)
    keys=[pixkey(x) for x in X]
    assert len(set(keys))==len(X)
    dat=b''.join(k+row.tobytes() for k,row in sorted(zip(keys,cache)))
    (opt.out/'guard.bin').write_bytes(dat)
    tab=read_table(opt.out/'guard.bin')
    for j,f in enumerate(names):
        for i,x in enumerate(X):
            pred=lookup(x/16.,tab,j)
            assert pred==(None if cache[i,j]==255 else cache[i,j]%10)
    with (opt.out/'coverage.csv').open('w',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('slot model den certified_all certified_test direct_all direct_test nonconstant_all nonconstant_test'.split())
        out.writerows(rows)
    with (opt.out/'test_status.csv').open('w',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('model denominator test_index digits_index certified label nonconstant'.split())
        out.writerows(status)
    with (opt.out/'different_labels.csv').open('w',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow(['model','denominator','digits_index','center_label','other_label']+[f'x{i}' for i in range(64)])
        out.writerows(witness)
    print('Columns: denominator, all cells, test cells, direct all, direct test, label changes all/test')
    for a,den in enumerate(DEN):print(den,np.sum([r[3:] for r in rows[a::4]],axis=0))
    print('Bytes',len(dat))
if __name__=='__main__':main()
