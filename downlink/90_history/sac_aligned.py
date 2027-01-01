from .sac_logratio_v2_dev import *
from . import sac_logratio_dev as v1, sac_logratio_v2_dev as v2
from .dev6 import read, D, digest
from .equiv_beams import canonical
from unittest.mock import patch
from copy import deepcopy
from pathlib import Path
OUT=a.OUT/'sac_aligned'
def inputs():
    path=h_mod.ROOT/'tmp_2b_groups'
    train=pickle.loads(path.read_bytes())
    model,groups=dev()
    split=read(a.OUT/'watch01/split.json')
    ids={(s['sc'],s['fr']) for g in train for s in g}
    assert len(train)==len(ids)==35 and ids=={(s,f) for s in split['train'] for f in (10,30,50,70,90)}
    for g in train:
        def fields():
            return canonical([(o['base'],o['rel'],o['bytes'],o['c']) for s in g for o in s['o'].values()])
        prev=fields()
        a.encode(model,g)
        assert fields()==prev
    print('verified',split['train'],len(ids),digest(path),a.ar.N,a.ar.phy.PT,a.RES)
    return train,[g for g in groups if g[0]['fr']==50],model

def aligned(seed, train_gs, dev_f50, model, episodes=600):
    torch.manual_seed(seed)
    rng = np.random.default_rng(2000 + seed)
    actor = Actor(hid=64)
    q1 = Critic(hid=64)
    q2 = Critic(hid=64)
    q1t = Critic(hid=64); q1t.load_state_dict(q1.state_dict())
    q2t = Critic(hid=64); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.tensor(np.log(0.2), requires_grad=True)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)
    opt_al = torch.optim.Adam([log_alpha], lr=5e-4)
    buf = ReplayBuffer(30000)

    tabs = [reference(g) for g in train_gs]
    steps = 0
    curve = []
    t_start = time.time()
    for ep in range(episodes):
        gi = int(rng.integers(0, len(train_gs)))
        g = train_gs[gi]
        tab = tabs[gi]
        n_users = len(g)
        slots = h_mod.draws(g, 100 + (ep % 5))
        st = a.empty(g)
        led = {}
        total = 0.0; values = []
        for t, (H, G, post) in enumerate(slots):
            x = obs_fn(g, st, H, t)
            if x is None:
                continue
            o_np, m_np = encode_obs_np(x, n_users)
            if steps < 100:
                act_np = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
            else:
                with torch.no_grad():
                    at, _ = actor.sample(torch.from_numpy(o_np)[None], torch.from_numpy(m_np)[None])
                    act_np = at[0].numpy()
            p, ids, mode = action_to_power_v2(act_np, n_users)
            st, led, r, _ = step_env_v2(g, st, led, H, G, post, t, p, ids, mode)
            u_cur = float(100.0 * utility(tab, st[0]))
            rew = u_cur / 5
            values.append(u_cur)
            done = 1.0 if t == 4 else 0.0
            nx = obs_fn(g, st, H, t + 1) if t < 4 else None
            if nx is None:
                rew *= 5 - t
                no_np = np.zeros_like(o_np)
                nm_np = np.zeros_like(m_np)
                done = 1.0
            else:
                no_np, nm_np = encode_obs_np(nx, n_users)
            total += rew
            buf.add(o_np, m_np, act_np, rew, no_np, nm_np, done)
            steps += 1
            if steps >= 100 and buf.size >= 64:
                sac_update(actor, q1, q2, q1t, q2t, opt_a, opt_q, log_alpha, opt_al, buf, rng, gamma=1.)

        if values:
            assert abs(total-np.mean(values+[values[-1]]*(5-len(values))))<1e-8
        curve.append(total)
    return actor,dict(steps=steps,train_seconds=time.time()-t_start,returns=curve)

def run_all():
    args=inputs()
    for name in ['v1','v2','aligned']:
        for i in range(3):
            base=OUT/f'{name}_{i}'
            if base.with_suffix('.json').exists():continue
            if name=='aligned':
                actor,info=aligned(i,*args)
            else:
                mod=v1 if name=='v1' else v2
                key='evaluate_dev' if name=='v1' else 'evaluate_dev_v2'
                evaluate=getattr(mod,key)
                saved=[]
                def capture(actor,*rest):
                    saved[:]=[actor]
                    return evaluate(actor,*rest)
                with patch.object(mod,key,capture):
                    info=(v1.train_seed if name=='v1' else v2.train_seed_v2)(i,*args)
                actor=saved[0]
                old=read(mod.OUT/'summary.json')['seeds'][i]['eval']
                info['delta']={k:info['eval'][k]-old[k] for k in ['u100','giou','niou','dual_tx','dual_rx']}
                print('old delta',info['delta'])
            torch.save(actor.state_dict(),base.with_suffix('.pt'))
            base.with_suffix('.json').write_text(json.dumps(info))
            print(name,i,'saved',info['steps'],flush=True)
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:run_all()
