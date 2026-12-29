"""Draw the two cost curves and a separated segment in the explicit Z2 family."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
navy='#15324A';teal='#006E66';gold='#B04721';muted='#466276'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.9,'axes.titlesize':12,'axes.titleweight':'bold',
 'axes.titlecolor':navy,'text.color':navy,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'pdf.fonttype':42})
fig, (a,b)=plt.subplots(1,2,figsize=(10.7,3.6))
fig.subplots_adjust(left=.066,right=.985,bottom=.185,top=.838,wspace=.30)
for ax in (a,b):
 ax.grid(axis='y',color='#D6E2E8',lw=.8)
 ax.set_axisbelow(True)
a.set_title('A   Two exact costs',loc='left',pad=11)
n=np.array([4,8,16,32,64,128])
a.plot(n,n,color=teal,marker='o',lw=2.4,label='Rational width')
a.plot(n,0*n+3,color=gold,lw=2.4,label='Adaptive rank')
a.set(xticks=[4,32,64,96,128],xlim=(1,132),ylim=(-5,136),yticks=[3,32,64,96,128],xlabel='Teacher profiles')
a.legend(loc='upper left',borderaxespad=.2)
s=np.arange(128,dtype=np.int64)
s=256*s**2+s
x=np.linspace(.5,1.5,501)
t=x[:,None]+s/(8*s[-1])
g=((t**2-1)/(1+t**2)**2).mean(axis=1)
b.set_title('B   Separated arguments, 128 profiles',loc='left',pad=11)
b.axhline(0,color=muted,ls='--',lw=1)
b.plot(x,g,color=teal,lw=2.5)
b.set(xlim=(.48,1.52),ylim=(-.45,.18),xticks=[.5,.75,1,1.25,1.5],yticks=[-.4,-.3,-.2,-.1,0,.1],ylabel='Score difference / 128',xlabel='First input coordinate')
b.scatter([x[0],x[-1]],[g[0],g[-1]],color=gold,zorder=4,s=25)
fig.savefig('costs.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None,'ModDate':None})
