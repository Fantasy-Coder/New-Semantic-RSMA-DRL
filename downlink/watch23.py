from .watch12 import *
from . import watch12 as orig
from .watch04 import store
import inspect
D=a.OUT/'watch23'
class Done(Exception):pass
def probe(gs,i):
    got={}
    adam=torch.optim.Adam.step
    def capture(opt,*args,**kwargs):
        frame=inspect.currentframe().f_back
        while frame.f_code is not orig.train.__code__:frame=frame.f_back
        f=frame.f_locals
        assert f['step']==f['epoch']==0
        got.update({k:f[k] for k in ('X','J','Z','L','adv','scores')})
        adam(opt)
        got['state']=f['net'].state_dict()
        raise Done()
    with patch.object(torch.optim.Adam,'step',capture):
        try:orig.train(gs,i)
        except Done:pass
    X,J,Z,L,A=[got[k] for k in ('X','J','Z','L','adv')]
    path=(orig.OUT if not i else a.OUT/'watch13'/str(i))/f'train{i}.json'
    hist=w.read(path)[0]
    assert np.array_equal(np.mean(got['scores'],0)*2,hist[1])
    assert torch.bincount(MT[J].long(),minlength=3).tolist()==hist[2]
    net=load('bc',i).train()
    @torch.no_grad()
    def logits(n):
        l=[]
        with n.mode.register_forward_hook(lambda m,x,y:l.append(y.clone())):
            n(X,greedy=True)
        return l[0]
    before=logits(net)
    def measure(l):
        return dict(gap=float((l[:,2]-l[:,0]).mean()),prob=l.softmax(1).mean(0).tolist(),counts=l.argmax(1).bincount(minlength=3).tolist(),flips=int((l.argmax(1)!=before.argmax(1)).sum()))
    res=dict(seed=i,n=len(J),before=measure(before),before_logits=before.tolist())
    grads=[]
    for name in ('full','cut'):
        n=copy.deepcopy(net)
        opt=torch.optim.Adam([p for k,p in n.named_parameters() if not k.startswith('critic.')],lr=.0001)
        mode=[]
        with n.mode.register_forward_hook(lambda m,x,y:mode.append(y)):
            _,_,lp,_=n(X,J,Z)
        assert torch.allclose(lp,L,atol=1e-5)
        ratio=(lp-L).exp()
        loss=-torch.minimum(ratio*A,ratio.clamp(.8,1.2)*A).mean()
        if name=='cut':
            enc=list(n.enc.parameters())
            dlp=torch.autograd.grad(loss,lp,retain_graph=True)[0]
            lm=mode[0].log_softmax(1)[torch.arange(len(J)),MT[J].long()]
            keep=torch.autograd.grad((dlp.detach()*lm).sum()-.01*n.hm-.005*n.hg-.001*n.hz,enc,retain_graph=True)
        loss=loss-.01*n.hm-.005*n.hg-.001*n.hz
        n.zero_grad();loss.backward()
        if name=='full':
            original={k:p.grad.clone() for k,p in n.named_parameters() if p.grad is not None}
        else:
            for p,g in zip(enc,keep,strict=True):p.grad=g
            assert all(torch.equal(p.grad,original[k]) for k,p in n.named_parameters() if p.grad is not None and not k.startswith('enc.'))
        grads.append(torch.cat([p.grad.flatten() for p in n.parameters() if p.grad is not None]))
        norm=torch.nn.utils.clip_grad_norm_(n.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if name=='full':assert all(torch.equal(v,got['state'][k]) for k,v in n.state_dict().items())
        y=logits(n);res[name]=dict(**measure(y),norm=float(norm));res[name+'_logits']=y.tolist()
    ent=grads[0]-grads[1]
    res['removed_norm']=float(ent.norm())
    res['cos']=float(torch.nn.functional.cosine_similarity(ent,grads[1],dim=0))
    ref=w.read(a.OUT/'watch22'/f'seed{i}.json')
    for k in ('before_logits','full_logits'):assert res[k]==ref[k]
    res['offset']=(res['cut']['gap']-res['full']['gap'])/(res['before']['gap']-res['full']['gap'])
    res['different']=int(sum(np.argmax(res['cut_logits'],1)!=np.argmax(res['full_logits'],1)))
    return res
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        gs=None
        for i in range(1 if '--pilot' in sys.argv else 3):
            path=D/f'seed{i}.json'
            if not path.exists() and '--report' not in sys.argv:
                if gs is None:gs=b.groups()
                store(path,probe(gs,i))
            r=w.read(path)
            print({k:v for k,v in r.items() if 'logits' not in k})


