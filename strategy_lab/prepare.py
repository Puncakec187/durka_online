from pathlib import Path
import numpy as np
import numba as nb
from .features import features

@nb.njit(cache=True)
def keys(x):
    # Exclude exact repeats across splits, including suit permutations and seat swaps.
    out=np.zeros((len(x),3),np.int64)
    for i in range(len(x)):
        for swap in range(2):
            a,b=x[i,swap],x[i,1-swap]
            v=np.zeros(4,np.int64)
            for s in range(4):
                for r in range(9):
                    j=4*r+s
                    v[s]|=(((a>>j)&1)+2*((b>>j)&1))<<(2*r)
            v[:3].sort()
            u=v[0]*262144+v[1]
            w=v[2]*262144+v[3]
            if not swap or u<out[i,0] or (u==out[i,0] and w<out[i,1]):
                out[i,0]=u
                out[i,1]=w
        out[i,2]=x[i,2]
    return out

def encode(x):
    f=features(x)
    n=x[:,2:3]
    return np.column_stack((f[:,1:],n,n==0,(n>0)&(n<=4),(n>4)&(n<=10),n>10,n%2)).astype('f')

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--prior",type=Path)
    opt=parser.parse_args()
    nb.set_num_threads(6)
    d=Path("dataset")
    rows=[]
    for split in ("train","val","test"):
        chunks=[np.load(f)["examples"] for f in sorted(d.glob(split+"-*.npz"))]
        if split=="train" and opt.prior:
            with np.load(opt.prior) as prior:
                y=prior['y'][:,0]
                z=np.zeros_like(y)
                chunks.append(np.column_stack((prior['x'],z,y,z))[y!=0])
        x=np.concatenate(chunks)
        assert np.all((x[:,0]&x[:,1])==0) and np.all(abs(x[:,3])==1)
        rows.append(x)
    # First occurrence always belongs to training or earlier split.
    x=np.concatenate(rows)
    k=keys(x)
    ok=np.zeros(len(k),bool)
    _,ix=np.unique(k.view('V24').ravel(),return_index=True)
    ok[ix]=True
    offset=0
    for name,r in zip(('train','val','test'),rows):
        good=r[ok[offset:offset+len(r)]]
        offset+=len(r)
        print(name,len(good),flush=True)
        np.savez(d/(name+'.npz'),x=encode(good),y=(good[:,3]>0).astype('f'),seeds=good[:,4])
