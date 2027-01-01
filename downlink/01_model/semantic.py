"""CPU-sized perception and downlink semantic interfaces. No training or inference jobs."""
import torch
from torch import nn


class LocalEncoder(nn.Module):
    """Six local height/return channels -> four latents and one occupancy logit."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(6,12,3,padding=1), nn.SiLU(),
            nn.Conv2d(12,12,3,padding=1,groups=12), nn.SiLU(),
            nn.Conv2d(12,4,1), nn.Tanh())
        self.head=nn.Conv2d(4,1,1)

    def forward(self,points_grid):
        f=self.net(points_grid)
        return f,self.head(f)


class PixelFusion(nn.Module):
    """All post-delivery operations are per pixel; a block cannot alter another."""
    def __init__(self):
        super().__init__()
        self.residual=nn.Sequential(nn.Conv2d(8,12,1),nn.SiLU(),nn.Conv2d(12,1,1))

    def forward(self,local,local_logit,aligned_remote,received):
        if received.shape!=local_logit.shape or local.shape!=aligned_remote.shape:
            raise ValueError("grid/mask mismatch")
        delta=self.residual(torch.cat([local,aligned_remote],dim=1))
        return torch.sigmoid(torch.where(received.bool(),local_logit+delta,local_logit))


class DemandActor(nn.Module):
    """Shared vehicle-level policy. Input has no RSU observation or ground truth."""
    def __init__(self):
        super().__init__()
        # mean occupancy, entropy, blocked fraction, relative x/y, past uncertainty
        self.emb=nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,16),nn.Tanh())
        self.rank=nn.Linear(16,1)
        self.level=nn.Linear(16,4)
        self.stop=nn.Linear(16,1)

    def forward(self,vehicle_view,eligible):
        f=self.emb(vehicle_view)
        scores=self.rank(f).squeeze(-1).masked_fill(~eligible.bool(),-torch.inf)
        m=eligible.unsqueeze(-1).to(f.dtype)
        stop=self.stop((f*m).sum(-2)/m.sum(-2).clamp_min(1))
        return torch.cat([scores,stop],dim=-1),self.level(f)


class ValueEstimator(nn.Module):
    """Predict signed Brier reduction, not a class probability. Public inputs only."""
    def __init__(self):
        super().__init__()
        # 4 pooled latents, RSU occupancy and entropy, request flag, level, rel x/y
        self.net=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,transmitter_view):
        return self.net(transmitter_view).squeeze(-1)


class SchedulerEncoder(nn.Module):
    """Fast controller state. Optional one relational layer; no fixed vehicle count."""
    def __init__(self,with_graph=False):
        super().__init__()
        self.node=nn.Sequential(nn.Linear(8,32),nn.Tanh())
        self.edge=nn.Sequential(nn.Linear(66,32),nn.Tanh()) if with_graph else None
        self.mix=nn.Sequential(nn.Linear(64,32),nn.Tanh())

    def forward(self,users,active,relations=None):
        # users [batch,K,8], active [batch,K], relations [batch,K,K,2]
        if users.ndim!=3 or users.shape[:2]!=active.shape:
            raise ValueError("invalid node mask")
        b,k,_=users.shape
        mask=active.bool()
        x=self.node(users)*mask.unsqueeze(-1)
        if self.edge is not None:
            if relations is None or relations.shape!=(b,k,k,2):
                raise ValueError("missing pair features")
            valid=mask[:,:,None] & mask[:,None,:] & ~torch.eye(k,dtype=torch.bool,device=x.device)
            pairs=torch.cat([x[:,:,None].expand(-1,-1,k,-1),
                             x[:,None].expand(-1,k,-1,-1),relations],-1)
            msg=self.edge(pairs)*valid.unsqueeze(-1)
            x=self.mix(torch.cat([x,msg.sum(2)/valid.sum(2,keepdim=True).clamp_min(1)],-1))
            x=x*mask.unsqueeze(-1)
        return x,x.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
