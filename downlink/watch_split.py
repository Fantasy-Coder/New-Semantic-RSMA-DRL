"""Metadata-only development split audit; no LiDAR, labels or held-out evaluation."""
from .watch01 import OUT,read,save
from .hppo_gae import ROOT,TRAIN,a
import json
def main():
    tr=set(TRAIN)
    dev={r['sc'] for r in read(OUT/'round0.json')['Common']}
    fit=set(a.ar.FIT)
    assert not tr&dev and fit<=tr and len(dev)==21
    meta=[json.loads(z) for z in (ROOT/'frames.jsonl').open()]
    alltr={r['scene_index'] for r in meta if r['split']=='train'}
    frame50={r['scene_index'] for r in meta if r['split']=='train' and r['frame']==50}
    remaining=alltr-tr-dev
    stats=dict(train=sorted(tr),fit=sorted(fit),dev=sorted(dev),outside_current=sorted(remaining),
        historical_frame50_possible=sorted(remaining&frame50),not_covered_by_frame50_only=sorted(remaining-frame50))
    print({k:len(v) for k,v in stats.items()})
    if not (OUT/'split.json').exists():save('split.json',stats)
    else:assert read(OUT/'split.json')==stats
if __name__=='__main__':main()
