"""Framewise control, identical patch stream and per-frame latent budget."""
from evaluate import *

def single(k):
    return nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,k//2),
                         nn.Linear(k//2,64),nn.SiLU(),nn.Linear(64,48))
def main():
    bank=torch.cat([pack(clips(d)) for d in TRAIN])
    tests={1:clips(1,60),5:clips(5)}
    results=[]
    for seed in SEEDS:
        for k in WIDTHS:
            torch.manual_seed(seed)
            net=single(k)
            # Restore the same minibatch RNG state as the joint encoder.
            torch.manual_seed(seed)
            model(k)
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0002)
            for step in range(STEPS):
                x=bank[torch.randint(len(bank),(BATCH,))].float().reshape(-1,48)/255-.5
                error=(net(x)-x).square().mean()
                opt.zero_grad()
                error.backward()
                opt.step()
                schedule.step()
            torch.save(net.state_dict(),f'weights/{seed}-{k}-single.pt')
            with torch.no_grad():
                for d,video in tests.items():
                    x=pack(video).reshape(-1,48).float()/255-.5
                    pred=unpack(torch.cat([net(a) for a in x.split(8192)])).add(.5).clamp(0,1).mul(255).round().byte().numpy()
                    T=range(TRACKS[d][0][0],48)
                    rows=[score(pred[t],video[t].numpy(),d,t) for t in T]
                    residual=pred[T.start:].astype(np.float32)-video.numpy()[T.start:]
                    results.append(dict(drive=d,run=f'{seed}-{k}-single',frames=len(rows),hits=sum(r['hit'] for r in rows),
                        psnr=psnr([r['mse'] for r in rows]),local=psnr([r['roi'] for r in rows]),
                        temporal=round(float(np.abs(np.diff(residual,axis=0)).mean()),3)))
    with open('demo/control.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)
    Path('demo/control.js').write_text('const controls='+json.dumps(results)+';')
if __name__=='__main__':main()
