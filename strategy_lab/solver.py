"""Bounded no-stock solver from the previous Trefa offline value experiment.

Return +1 for a forced win by the next leader, -1 for a forced loss,
and 0 for an unresolved search. The cache uses full state checks.
Bit index = 4 * rank + suit, with suit 3 always trump.
"""
# Do not disk-cache the recursive Numba lookup on Windows.
import numba as nb
import numpy as np

R=[sum(1<<j for j in range(36) if i//4==j//4) for i in range(36)]
D=[sum(1<<j for j in range(36) if (j%4==i%4 and j>i or j%4==3 and i%4!=3)) for i in range(36)]
TR=sum(1<<j for j in range(3,36,4))
ranks=np.array(R,np.int64);beats=np.array(D,np.int64)
@nb.njit
def count(a):
    s=0
    while a:s+=1;a&=a-1
    return s
@nb.njit
def idx(x):
    return int(np.log2(x))
@nb.njit
def lookup(a,b,board,match,room,took,arr,budget):
    if not a:return 1
    if not b:return -1
    if not board:
        if not (a & (a-1)):return 1
        moves=a
        room=min(6,count(b))
    else:
        moves=match&a if room else 0
        if took and min(count(moves),room)>=count(a)-1:return 1
        if moves==a and count(a)<=min(room,count(b)):return 1
    # In a bout board and hands determine throw-in choices. Keep capacity and took in key.
    key=board | (room<<36) | (took<<40)
    ix=(a*214013 ^ (a>>16)*137 ^ b*100003 ^ (b>>16)*89 ^ key*7 ^ (key>>16)*5683) & (len(arr)-1)
    if arr[ix,0]==a and arr[ix,1]==b and arr[ix,2]==key:
        return arr[ix,3]
    budget[0]-=1
    if budget[0]<0:return 0
    result=-1
    while moves:
        q=moves&~TR
        if not q:q=moves
        c=q&-q;moves^=c
        left=a^c
        if not left:
            result=1;break
        i=idx(c);newmatch=match|ranks[i]
        replies=0 if took else beats[i]&b
        score=1
        while replies:
            rr=replies&~TR
            if not rr:rr=replies
            d=rr&-rr; replies^=d
            score=lookup(left,b^d,board|c|d,newmatch|ranks[idx(d)],room-1,0,arr,budget)
            if score==0:return 0
            if score<0:break
        if score>0:
            score=lookup(left,b,board|c,newmatch,room-1,1,arr,budget)
            if score==0:return 0
            if score>0:
                result=1;break
    if result==-1 and board:
        if took:result=lookup(a,b|board,0,0,0,0,arr,budget)
        else:result=-lookup(b,a,0,0,0,0,arr,budget)
        if result==0:return 0
    arr[ix,0]=a;arr[ix,1]=b;arr[ix,2]=key;arr[ix,3]=result
    return result
@nb.njit(parallel=True)
def labels(positions,cap):
    out=np.zeros((len(positions),2),np.int64)
    for k in nb.prange(32):
        arr=np.zeros((32768,4),np.int64)
        budget=np.zeros(1,np.int64)
        for i in range(k,len(positions),32):
            a,b=positions[i]
            budget[0]=cap
            out[i,0]=lookup(a,b,0,0,0,0,arr,budget)
            out[i,1]=cap-budget[0]
    return out
