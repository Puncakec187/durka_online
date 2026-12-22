"""Trump is suit 3, rank-major bit indices. First hand has initiative."""
import numpy as np
import numba as nb
@nb.njit(cache=True)
def side(a,b):
    n=t=su=tu=dup=ca=ct=0
    mx=unsafe=combo=matched=free=total=zero=0
    suits=0
    for r in range(9):
        x=0;q=0;bad=0;mine=0
        for s in range(4):
            i=r*4+s
            if (b>>i)&1:q+=1
            if not (a>>i)&1:continue
            n+=1;x+=1
            covered=0;count=0
            for j in range(36):
                if not (b>>j)&1:continue
                if j%4==s and j>i:covered+=1
                elif j%4==3 and s!=3:count+=1
            total+=count+covered
            if count+covered==0:unsafe+=1;bad+=1
            if s==3:t+=1;tu+=r;ct+=covered==0
            else:
                su+=r;ca+=covered==0
                mine+=1
                suits|=1<<s
        if x:
            dup+=x-1
            mx=max(mx,x)
            if bad:free+=x
            combo+=max(0,mine-1)
            matched+=q
    bulk=n-t-((suits&1)+((suits>>1)&1)+((suits>>2)&1))
    return (n,t,su,tu,dup,bulk,ca,ct,unsafe,free,combo,matched,total,mx,int(n==1),int(n==2),int(n==3),int(t==0),int(n==t),int(n-unsafe<=1),max(n-6,0))
@nb.njit(parallel=True,cache=True)
def features(x):
    out=np.ones((len(x),43))
    for k in nb.prange(len(x)):
        a,b=x[k,0],x[k,1]
        our=side(a,b);their=side(b,a)
        for j in range(21):
            out[k,1+j]=our[j]
            out[k,22+j]=their[j]
    return out
