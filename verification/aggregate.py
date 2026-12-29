"""Check crossing counts and an independent separated switch for Z2."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import csv
import sys

def load(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def switch(n):
    # Along x=(u,1/(8*s_max),0) all arguments are positive and distinct
    # on [1/2,3/2]. At the left endpoint all are below one, at the
    # right all are above one.
    s = [2*n*i*i + i for i in range(n)]
    low,high = F(1,2),F(3,2)
    shifts = [F(y,8*s[-1]) for y in s]
    sep = min(b-a for a,b in zip(shifts,shifts[1:]))
    assert sep>0 and high**2 + F(1,8*s[-1])**2 < 9
    for u,sg in [(low,-1),(high,1)]:
        args = [u+v for v in shifts]
        assert len(set(map(abs,args)))==n
        assert all(t>0 and sg*(t*t-1)>0 for t in args)
        assert sg*sum((t*t-1)/(1+t*t)**2 for t in args)>0
    return sep

def check(root):
    classes = load(root/'classification.csv')
    crossings = load(root/'crossings.csv')
    assert len(crossings)==478 and len(classes)==40
    assert len(set(c['digits_index'] for c in crossings))==37
    assert len(set((c['model'],c['den'],c['digits_index']) for c in crossings))==478
    assert len(set((c['model'],c['den']) for c in classes))==40
    tally = Counter((int(v['den']),int(v['rank'])) for v in crossings)
    assert all(int(v['rank'])==min(64,int(v['model'].split('_')[-1])) for v in crossings)
    assert min(int(v['margin_e9']) for v in crossings)>0
    assert min(int(v['separation_e12']) for v in crossings)>0
    for v in classes:
        assert int(v['rank0'])+int(v['full_rank'])==1797
        assert int(v['full_rank'])==sum(x['model']==v['model'] and x['den']==v['den'] for x in crossings)
        tally[int(v['den']),0]+=int(v['rank0'])
    for den,expected in [(128,[35811,28,25,76]),(64,[35591,84,72,193])]:
        actual=[tally[den,r] for r in [0,32,48,64]]
        assert actual==expected and sum(actual)==35940
        print(f'Rank counts at radius 1/{den} in order 0, 32, 48, 64:',*actual)
    print('20 classifiers and 37 distinct mixed image indices over 478 cases.')

if __name__=='__main__':
    assert __debug__
    for n in (3,4,5,6,8,12,16,32,64,128):
        gap=switch(n)
        print(f'Z2, n={n}. Separated segment passed with gap {gap}.')
    if sys.argv[1:]:
        check(Path(sys.argv[1]))
