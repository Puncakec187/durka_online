"""Train an offline position value model. Every epoch is restartable."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

root=Path("strategy_lab")/"v1"
root.mkdir(exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument("--epochs",type=int,default=16)
args=parser.parse_args()
torch.set_num_threads(3)
torch.manual_seed(321)
device="cuda" if torch.cuda.is_available() else "cpu"
if device=="cuda":
    torch.cuda.set_per_process_memory_fraction(.29)
    torch.set_float32_matmul_precision("high")
print("Training",device,flush=True)
def load(split):
    with np.load(Path("dataset")/(split+".npz")) as d:
        return torch.from_numpy(d["x"]).to(device),torch.from_numpy(d["y"]).to(device)
x,y=load("train")
vx,vy=load("val")
std,mu=torch.std_mean(x,dim=0)
std=std.clamp_min(.05)
x.sub_(mu).div_(std)
vx.sub_(mu).div_(std)
net=nn.Sequential(nn.Linear(48,96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)).to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
loss=nn.BCEWithLogitsLoss()
best=float("inf")
last=root/"resume.pt"
start=0
if last.exists():
    state=torch.load(last,map_location=device,weights_only=True)
    assert torch.allclose(state["mu"],mu) and torch.allclose(state["std"],std)
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    start,best=state["epoch"],state["best"]
    torch.set_rng_state(state["rng"].cpu())
    if device=="cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())
for epoch in range(start+1,args.epochs+1):
    t=time.perf_counter()
    if epoch in (9,17,30):
        for g in opt.param_groups:g["lr"]*=.5
    net.train()
    for ids in torch.randperm(len(x),device=device).split(8192):
        opt.zero_grad(set_to_none=True)
        objective=loss(net(x[ids]).flatten(),y[ids])
        objective.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred=net(vx).flatten()
        val=loss(pred,vy).item()
        assert np.isfinite(val)
        acc=((pred>0)==vy.bool()).float().mean().item()
    if val<best:
        arrays={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
        np.savez(root/"best.tmp.npz",mu=mu.cpu().numpy(),std=std.cpu().numpy(),epoch=epoch,
                 loss=val,train_size=len(y),val_size=len(vy),**arrays)
        os.replace(root/"best.tmp.npz",root/"best.npz")
        best=val
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best,
                    mu=mu,std=std,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=="cuda" else None),root/"resume.tmp")
    os.replace(root/"resume.tmp",last)
    row=dict(epoch=epoch,loss=round(val,6),accuracy=round(acc,5),seconds=round(time.perf_counter()-t,2))
    print(row,flush=True)
    with (root/"history.jsonl").open("a") as out:out.write(json.dumps(row)+"\n")
