"""Recompute probe hit rates at three tolerances, verify pairing and split."""
from evaluate import *

def audit():
    x=torch.arange(2*232*768*3).reshape(2,232,768,3)
    assert torch.equal(unpack(pack(x)),x)
    assert set(TRAIN).isdisjoint(TRACKS)
    hashes={}
    for line in Path('frames.sha256').read_text().splitlines():
        digest,name=line.split()
        assert digest==hashlib.sha256(Path(name).read_bytes()).hexdigest()
        assert digest not in hashes
        hashes[digest]=name
    assert len(hashes)==288
    frames=list(csv.DictReader(open('demo/frames.csv')))
    table=list(csv.DictReader(open('demo/scores.csv')))
    assert len(frames)==88*13 and len(table)==26
    for drive in ['5','1']:
        for k in WIDTHS:
            for loss in ['standard','detail']:
                keys=[f'{s}-{k}-{loss}' for s in SEEDS]
                rows=[r for r in table if r['drive']==drive and r['run'] in keys]
                assert len(rows)==3
                rates=[]
                for tol in [.25,1/3,.5]:
                    counts=[]
                    for key in keys:
                        group=[r for r in frames if r['drive']==drive and r['run']==key]
                        count=sum(np.hypot(int(r['x'])-int(r['u']),int(r['y'])-int(r['v']))<=tol*int(r['w']) for r in group)
                        counts.append(int(count))
                        if tol==1/3:
                            assert count==int(next(r for r in rows if r['run']==key)['hits'])
                    rates.append(round(float(np.mean(counts)*100/len(group)),2))
                print(drive,96//k,loss,round(float(np.mean([float(r['psnr']) for r in rows])),3),rates)
if __name__=='__main__':audit()
