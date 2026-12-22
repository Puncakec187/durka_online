from pathlib import Path
import numpy as np
import json
folder=Path(__file__).parent/"v1"
def predict(x):
    with np.load(folder/"best.npz") as w:
        h=(x-w["mu"])/w["std"]
        for i in ("0","2","4","6"):
            h=h@w[i+".weight"].T+w[i+".bias"]
            if i!="6":h=np.maximum(0,h)
        return h.ravel()
if __name__=="__main__":
    with np.load("dataset/test.npz") as test:
        x,y=test["x"],test["y"]
    z=predict(x)
    w=np.load(folder/"best.npz")
    report={"epoch":int(w["epoch"]),"train":int(w["train_size"]),"val":int(w["val_size"])}
    for name,m in [("test",x[:,42]>=0),("end",x[:,42]==0),("draw",x[:,42]>0)]:
        report[name]=dict(n=int(m.sum()),accuracy=float(((z[m]>0)==y[m]).mean()),loss=float(np.logaddexp(0,z[m]*(1-2*y[m])).mean()))
    print(report)
    (folder/"metrics.json").write_text(json.dumps(report,indent=2))
