"""Close the three narrowest 1/64 proof gaps outside the test set."""
from guard import *
def local(file,X):
    with np.load(file) as z:w,b,q,v,d=[z[k].astype(float) for k in ('W','b','Q','V','d')]
    w/=2;b/=2
    dp,M3=polar(q)
    A,B=scaled(w,44),scaled(b,44)
    x=X*16
    z=(x@A+256*B)/2.**52
    y=activation(z[None],q)[0]@v+d;k=int(y.argmax())
    lo=np.maximum(0,x-4);hi=np.minimum(256,x+4)
    N=64
    total=0
    for j in range(10):
        if j==k:continue
        stack=[(lo.copy(),hi.copy())]
        vs=v[:,k]-v[:,j]
        while stack:
            total+=1
            assert total<2000
            l,h=stack.pop();m=l+h;t=h-l
            Z=m@A+512*B;R=t@abs(A)
            assert (abs(Z)+R<=8*2**53).all() and np.max(R)<=2**53
            z=Z/2.**53;r=R/2.**53
            gd=derivatives(z+r*np.linspace(-1,1,N+1)[:,None],dp)
            err=.5*M3*r*r/(N*N)
            a=gd.min(axis=0)-err;b=gd.max(axis=0)+err
            center=((a+b)*.5*vs)@w.T
            width=((b-a)*.5*abs(vs))@abs(w.T)
            c=activation(z[None],q)[0]@vs+d[k]-d[j]
            # Exact 1D interpolation bound with the mean derivative as slope.
            slope=(a+b)*.5
            g=r*np.linspace(-1,1,N+1)[:,None]
            res=activation(z+g,q)-g*slope
            pad=.5*curvature(q)*r*r/N**2
            lb=(np.min(vs*res,axis=0)-abs(vs)*pad).sum()+d[k]-d[j]-(abs(center)*t/512).sum()
            if lb>1e-5:continue
            old=t.sum()
            h[center-width>1e-5]=l[center-width>1e-5]
            l[center+width< -1e-5]=h[center+width< -1e-5]
            if (h-l).sum()<old:
                stack.append((l,h));continue
            ix=np.argmax((h-l)*width)
            assert h[ix]-l[ix]>1,(j,lb,c,old)
            split=(l[ix]+h[ix])//2
            hh=h.copy();hh[ix]=split
            ll=l.copy();ll[ix]=split
            stack.extend([(l,hh),(ll,h)])
    return k,total

if __name__=='__main__':
    if not __debug__:raise RuntimeError("Keep assertions enabled")
    parser=argparse.ArgumentParser()
    parser.add_argument('arrays',type=Path,nargs='?',default=HERE.parent/'arrays')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    data=load_digits().data.astype(np.int64)
    codes=read_table(args.out/'guard.bin')
    ar=np.stack([np.frombuffer(codes[pixkey(x)],dtype='uint8') for x in data])
    with (args.out/'different_labels.csv').open() as fp:
        contrasts={(rec['model'],int(rec['digits_index'])) for rec in csv.DictReader(fp) if int(rec['denominator'])==64}
    names=sorted(args.arrays.glob('base_*.npz'))
    rows=[]
    for j,f in enumerate(names):
        for i in np.flatnonzero(ar[:,j]//10>2):
            if (f.stem,i) in contrasts:continue
            winner,n=local(f,data[i]);assert winner==ar[i,j]%10
            rows.append([f.stem,i,winner,n])
    assert len(rows)==3 and len(contrasts)==349
    assert len(rows)+len(contrasts)+np.sum(ar//10<=2)==35940
    with (args.out/'complete.csv').open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(['model','digits_index','winner','iterations'])
        writer.writerows(rows)
    print('Closed all three 1/64 cells',rows)
