import json,csv
from .tiny_ppo import torch,Policy,OUT
from .fast import fast,seq,read,threadpool_limits,np,episode

def main():
    model,groups=read('test')
    agents={'A':fast,'F':fast,'Common':lambda g,s,h,e,t,p:fast(g,s,h,e,t,'C')}
    for i in range(3):
        p=Policy()
        ck=torch.load(OUT/f'{i}.pt',map_location='cpu',weights_only=True)
        p.actor.load_state_dict(ck['actor']);p.actor.eval()
        print(i,ck['epoch'])
        agents['P'+str(i)]=p
    rows=[];summary={}
    for err in [0,.1]:
        for idx,g in enumerate(groups):
            pairs=seq(g,err)
            for key in np.roll(list(agents),idx%len(agents)):
                agent=agents[key]
                batch=episode(g,pairs,'F' if key=='F' else 'A',err,model,agent)
                for r in batch:r['tag']=str(key)
                rows.extend(batch)
        for key,agent in agents.items():
            sub=[r for r in rows if r['tag']==key and r['err']==err]
            times=[r['ms'] for r in sub if r['active']]
            tx=[r for r in sub if r['tx']]
            d=dict(iou=np.mean([r['iou'] for r in sub])*100,active_ms=np.percentile(times,[50,95]).tolist(),
                   all_ms=np.percentile([r['ms'] for r in sub],[50,95]).tolist(),
                   first_ms=np.percentile([r['ms'] for r in sub if r['slot']==1],[50,95]).tolist(),
                   calls=len(times),tx=len(tx),common=sum(r['p_sent']==0 for r in tx),mixed=sum(r['mixed'] for r in tx),
                   power=np.mean([r['alpha'] for r in tx]),fallback=getattr(agent,'fallback',0))
            if key.startswith('P'):
                assert agent.calls==len(times)
                agent.calls=agent.fallback=0
            summary[str(err)+key]=d
            print(err,key,d,flush=True)
    with (OUT/'test.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):main()

