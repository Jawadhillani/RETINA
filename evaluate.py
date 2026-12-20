"""Evaluate reconstructions and two fixed localization probes on unseen recordings."""
from train import *
import csv, hashlib
# Offsets from the beginning of each 48-frame excerpt. Approximate center and width.
TRACKS={
 1:[(0,392,94,8),(3,394,94,8),(6,395,93,8),(9,396,94,8),(12,399,92,8),
    (15,400,90,8),(18,401,88,8),(21,405,84,8),(24,409,84,8),(27,413,83,8),
    (30,413,81,8),(33,415,80,8),(36,421,74,8),(39,420,71,8),(42,428,67,8),(45,433,64,8),(47,435,63,8)],
 5:[(8,214,90,15),(12,230,90,16),(16,246,86,17),(18,255,90,18),(20,263,97,18),(22,271,93,18),(24,279,90,19),
    (28,296,82,20),(32,315,81,21),(36,335,75,23),(40,360,75,25),(44,394,72,28),(47,426,65,30)]
}
def center(d,t):
    T,*cols=zip(*TRACKS[d])
    return tuple(round(float(np.interp(t,T,v))) for v in cols)
def template(n):
    a=np.zeros((n,n),np.float32)
    cv2.polylines(a,[np.array([[n//2,1],[1,n-2],[n-2,n-2]],np.int32)],True,1.,2)
    return a
TEMPLATES=[template(n) for n in (15,19,23,27,31)]
def locate(img,d):
    # No per-frame ground truth passed to the probe.
    x,y,w,h=(370,45,95,75) if d==1 else (170,35,310,100)
    r,g,b=img[y:y+h,x:x+w].astype(np.float32).transpose(2,0,1)
    chroma=np.maximum(r-(g+b)*.5,0)
    if d==1:
        _,score,_,(u,v)=cv2.minMaxLoc(cv2.GaussianBlur(chroma,(3,3),.75))
    else:
        def match(a):
            n=len(a)//2
            _,s,_,(i,j)=cv2.minMaxLoc(cv2.matchTemplate(chroma,a,cv2.TM_CCOEFF_NORMED))
            return s,i+n,j+n
        score,u,v=max(map(match,TEMPLATES))
    return x+u,y+v
def score(im,ref,d,t):
    x,y,w=center(d,t)
    u,v=locate(im,d)
    e=(im.astype(np.float32)-ref)**2
    roi=e[y-w//2:y-w//2+w,x-w//2:x-w//2+w]
    return dict(t=t,x=x,y=y,w=w,u=u,v=v,hit=int(np.hypot(u-x,v-y)<=w/3),
                mse=float(e.mean()),roi=float(roi.mean()))
def psnr(v):
    return round(float(10*np.log10(255**2/np.mean(v))),3) if np.mean(v)>0 else None
@torch.inference_mode()
def evaluate():
    out=Path('demo')
    out.mkdir(exist_ok=True)
    records=[]; aggregates=[]
    for d,start in [(1,60),(5,0)]:
        T=range(TRACKS[d][0][0],48)
        video=clips(d,start)
        x=pack(video).float()/255-.5
        for key in ['source']+[f'{s}-{k}-{l}' for s in SEEDS for k in WIDTHS for l in ('standard','detail')]:
            if key=='source':pred=video.numpy()
            else:
                net=model(int(key.split('-')[1]))
                net.load_state_dict(torch.load(f'weights/{key}.pt',weights_only=True))
                pred=unpack(torch.cat([net(a) for a in x.split(8192)])).add(.5).clamp(0,1).mul(255).round().byte().numpy()
            rows=[score(pred[t],video[t].numpy(),d,t) for t in T]
            records.extend([dict(drive=d,run=key,**r) for r in rows])
            residual=pred[T.start:].astype(np.float32)-video.numpy()[T.start:]
            summary=dict(drive=d,run=key,frames=len(rows),hits=sum(r['hit'] for r in rows),
                        psnr=psnr([r['mse'] for r in rows]),local=psnr([r['roi'] for r in rows]),
                        temporal=round(float(np.abs(np.diff(residual,axis=0)).mean()),3))
            aggregates.append(summary)
            if key=='source' or key.startswith('7-'):
                for i in range(T.start,48,8):
                    strip=np.vstack(pred[i:i+8])[:,:,::-1]
                    path=str(out/f'{d}-{key}-{i}.webp')
                    if not Path(path).exists(): assert cv2.imwrite(path,strip,[cv2.IMWRITE_WEBP_QUALITY,101])
                    assert np.array_equal(cv2.imread(path),strip)
    (out/'results.js').write_text('const results='+json.dumps(aggregates)+';\nconst tracks='+json.dumps([r for r in records if r['run']=='source' or r['run'].startswith('7-')])+';')
    for file,data in [('frames',records),('scores',aggregates)]:
        with open(out/(file+'.csv'),'w') as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys()); writer.writeheader();writer.writerows(data)
    with open('frames.sha256','w') as f:
        for d in (*TRAIN,1,5):
            for i in range(48):
                path=Path(f'data/{d}/{i+(60 if d==1 else 0):010d}.png')
                print(hashlib.sha256(path.read_bytes()).hexdigest(),path,file=f)
if __name__=='__main__':evaluate()
