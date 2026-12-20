"""Small temporal patch autoencoder. All clips consist of consecutive frame pairs."""
from pathlib import Path
import cv2, torch, numpy as np
from torch import nn
import json
torch.set_num_threads(4)
TRAIN=(2,9,11,13)
SEEDS=(7,23,41)
WIDTHS=(12,6)
STEPS=1500
BATCH=1024
def frame(d,i):
    a=cv2.imread(f'data/{d}/{i:010d}.png')
    assert a is not None
    return cv2.resize(a,(768,232),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
def clips(d,start=0):
    return torch.from_numpy(np.stack([frame(d,i) for i in range(start,start+48)]))
def pack(x):
    return x.reshape(-1,2,58,4,192,4,3).permute(0,2,4,1,3,5,6).reshape(-1,96)
def unpack(x):
    return x.reshape(-1,58,192,2,4,4,3).permute(0,3,1,4,2,5,6).reshape(-1,232,768,3)
def model(k):
    return nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,k),nn.Linear(k,64),nn.SiLU(),nn.Linear(64,96))
def weight(x):
    p=x.view(-1,2,4,4,3)
    sat=p.amax(-1)-p.amin(-1)
    g=p.mean(-1)
    edge=torch.nn.functional.pad(g.diff(dim=2).abs(),(0,0,1,0))+torch.nn.functional.pad(g.diff(dim=3).abs(),(1,0))
    return (1+8*sat+6*edge)[...,None].expand_as(p).reshape_as(x)
def train():
    bank=torch.cat([pack(clips(d)) for d in TRAIN])
    out=Path('weights')
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        for k in WIDTHS:
            for loss in ('standard','detail'):
                torch.manual_seed(seed)
                net=model(k)
                opt=torch.optim.AdamW(net.parameters(),lr=.002)
                schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0002)
                history=[]
                for step in range(STEPS):
                    x=bank[torch.randint(len(bank),(BATCH,))].float()/255-.5
                    e=(net(x)-x).square()
                    if loss=='detail':
                        w=weight(x)
                        error=(w*e).sum()/w.sum()
                    else:error=e.mean()
                    opt.zero_grad()
                    error.backward()
                    opt.step()
                    schedule.step()
                    if step%100==99:history.append(float(error.detach()))
                name=f'{seed}-{k}-{loss}'
                torch.save(net.state_dict(),out/(name+'.pt'))
                (out/(name+'.json')).write_text(json.dumps(history))
                print(name,history[-1],flush=True)
if __name__=='__main__':train()
