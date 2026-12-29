"""Certify the adaptive worst-case rank in every 1/64 and 1/128 box."""
from pathlib import Path
import numpy as np
import csv,sys
from train import root,images,teacher
from center_fiber.check import integral,Teacher,S
from cache.guard import pixkey,read_table

def basis_rank(W):
    p=2147483647
    M=W.copy()%p
    for i in range(min(M.shape)):
        j=next(t for t in range(i,len(M)) if M[t,i])
        M[[i,j]]=M[[j,i]]
        M[i]=(M[i]*pow(int(M[i,i]),-1,p))%p
        c=M[:,i].copy();c[i]=0;M=(M-c[:,None]*M[i,None,:])%p
    return min(M.shape)
def check(file,z,records,X,index):
    T=Teacher(file);k=basis_rank(T.W)
    polys,_=integral(z['Q'])
    assert all((a[0]-a[2]+a[4]-a[6]) or (a[1]-a[3]+a[5]-a[7]) for a in polys)
    def verify(x,y,l,h):
        # Segment between dyadic points x and y. Endpoints and all
        # preactivation bounds are computed with integers.
        if min(np.minimum(x-l,h-x))<=0 or min(np.minimum(y-l,h-y))<=0:return
        p,q=T.evaluate(np.vstack([x,y]))
        a=int(np.argmax(p));b=int(np.argmax(q))
        if a==b or not np.all(T.V[:,a]!=T.V[:,b]):return
        if p[a]-p[b]<=2*T.round or q[b]-q[a]<=2*T.round:return
        change=(max(abs(x-y))*T.lip_num+T.lip_den-1)//T.lip_den
        margin=min(p[a],p[b])-max(p[j] for j in range(10) if j not in (a,b))-2*(T.round+change)
        if margin<=0:return
        t=abs(x@T.W+T.b)
        step=max(abs((x-y)@T.W))
        ts=sorted(t)
        sep=min(v-u for u,v in zip(ts,ts[1:]))-2*step
        if sep<=0:return
        return [a,b,int(margin*10**9//T.scale),int(sep*10**12//T.D)]
    digits=np.array([int(r['digits_index']) for r in records])
    den=np.array([int(r['denominator']) for r in records])
    p=X[digits];q=np.array([[int(r[f'x{i}']) for i in range(64)] for r in records])/256
    l=np.maximum(0,p-1/den[:,None]);h=np.minimum(1,p+1/den[:,None])
    assert (q>=l).all() and (q<=h).all()
    # Move both points into the open box and search for a short crossing.
    a=teacher(p,z).argmax(1)
    mid=(h+l)/2
    u=p+(mid-p)*1.e-7;v=q+(mid-q)*1.e-7
    assert np.all(teacher(u,z).argmax(1)==a) and np.all(teacher(v,z).argmax(1)!=a)
    todo=set(range(len(records)))
    def point(y):return np.rint(y*S).astype('int64').astype(object)
    for t in range(39):
        r=(u+v)/2; keep=teacher(r,z).argmax(1)==a
        u[keep]=r[keep];v[~keep]=r[~keep]
        if t in (24,29,34,38):
            for i in sorted(todo):
                row=verify(point(u[i]),point(v[i]),point(l[i]),point(h[i]))
                if row:
                    index.append([file.stem,int(den[i]),int(digits[i]),k,t+1,*row])
                    todo.remove(i)
        if not todo:break
    assert not todo,(file,todo)
def main():
    assert __debug__
    X,*_=images()
    cache=read_table(root/'cache/guard.bin')
    data=np.stack([np.frombuffer(cache[pixkey(y)],dtype='uint8') for y in (X*16).astype('int64')])
    def read(f):
        with (root/'cache'/f).open() as stream:return list(csv.DictReader(stream))
    rec=read('different_labels.csv');extra=read('complete.csv');out=[]
    tally=[]
    for j,file in enumerate(sorted((root/'arrays').glob('base*.npz'))):
        records=[r for r in rec if r['model']==file.stem]
        with np.load(file) as z:check(file,z,records,X,out)
        for den in (64,128):
            active=[r for r in records if int(r['denominator'])==den]
            mixed={int(r['digits_index']) for r in active}
            constant=set(np.where(data[:,j]//10<=(2 if den==64 else 3))[0])
            if den==64:constant.update(int(r['digits_index']) for r in extra if r['model']==file.stem)
            assert not constant.intersection(mixed) and len(mixed)==len(active)
            assert constant.union(mixed)==set(range(1797))
            tally.append([file.stem,den,len(constant),len(mixed)])
    for name,header,rows in [('crossings','model den digits_index rank bisections first second margin_e9 separation_e12',out),('classification','model den rank0 full_rank',tally)]:
        with (root/'results'/f'{name}.csv').open('w',newline='') as f:
            wr=csv.writer(f,lineterminator='\n');wr.writerow(header.split());wr.writerows(rows)
    print('Verified all',len(out),'short crossing certificates, with minimal margin and separation in scaled units', min(r[-2] for r in out),min(r[-1] for r in out))
if __name__=='__main__':main()
