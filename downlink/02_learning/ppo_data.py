import json, pickle, collections
from .evaluate import ROOT,load,codec,fit,prepare
def build():
    splits={r['scene_index']:r['split'] for r in map(json.loads,(ROOT/'frames.jsonl').open())}
    tr=[15,26,39]+[i for i in sorted(splits) if splits[i]=='train' and i not in (15,26,39)][:21]
    data=load([(v,i) for i,v in splits.items() if v!='train' or i in tr],codec)
    model=fit([s for s in data if s['sc'] in tr[:3]])
    groups=collections.defaultdict(list)
    for s in data:groups[s['sc'],s['fr']].append(s)
    for g in groups.values():prepare(g,model,(1,2))
    for split in ['train','val','test']:
        with (ROOT/('tmp_ppo_'+split)).open('wb') as f:
            pickle.dump((model,[groups[k] for k in sorted(groups) if splits[k[0]]==split]),f,protocol=5)
def read(split):
    with (ROOT/('tmp_ppo_'+split)).open('rb') as f:return pickle.load(f)
if __name__=='__main__':build()
