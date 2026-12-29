"""Conditional logits only. No optimization, exploration, inference or rollout entry point."""
from dataclasses import dataclass
import torch
from torch import nn
from .decision import FRACTIONS, WEIGHTS, FILL, modes
from .semantic import SchedulerEncoder


@dataclass(frozen=True)
class ChoiceSet:
    # Factorization prevents multiplicity of mixed modes from setting mode priors.
    groups: tuple  # (family, group, private); 0 silent, 1 broadcast, 2 private, 3 mixed
    membership: torch.Tensor  # candidate, user, [decode common or private, decode private]
    family: torch.Tensor
    power_mask: torch.Tensor

    @classmethod
    def for_users(cls, users, antennas=4, access="rsma", device="cpu"):
        """One catalogue per ordered set of present vehicle IDs and access technology."""
        users = tuple(users)
        if not users or users != tuple(sorted(users)):
            raise ValueError("need an ordered nonempty list")
        allowed = {}
        for mode in modes(users, antennas=antennas, access=access):
            f = (0 if not mode.group else 1 if mode.alpha == 1 else
                 2 if mode.alpha == 0 else 3)
            allowed.setdefault((f, mode.group, mode.private), set()).add(mode.alpha)
        groups = tuple(allowed)
        membership = torch.tensor([[[k in group, k in private] for k in users]
                                   for _, group, private in groups], device=device)
        family = torch.tensor([f for f, _, _ in groups], device=device)
        powers = torch.tensor([[a in allowed[g] for a in FRACTIONS] for g in groups],
                              device=device)
        return cls(groups, membership, family, powers)


class DownlinkActor(nn.Module):
    """One RSU. Batch entries share an ordered vehicle-ID catalogue.

    Inputs are visible real-valued estimates. No realized SINR, current ACK,
    hidden local sensor data, full occupancy target, or offline marginal gain.
    """
    def __init__(self, with_graph=False):
        super().__init__()
        self.encoder = SchedulerEncoder(with_graph=with_graph)
        self.family = nn.Linear(32, 4)
        self.group = nn.Sequential(nn.Linear(98, 24), nn.Tanh(), nn.Linear(24, 1))
        self.power = nn.Sequential(nn.Linear(98, 24), nn.Tanh(), nn.Linear(24, len(FRACTIONS)))
        self.weight = nn.Sequential(nn.Linear(131, 24), nn.Tanh(), nn.Linear(24, len(WEIGHTS)))
        self.fill = nn.Sequential(nn.Linear(133, 24), nn.Tanh(), nn.Linear(24, len(FILL)))
        self.value = nn.Sequential(nn.Linear(32, 24), nn.Tanh(), nn.Linear(24, 1))

    def candidates(self, users, catalogue, relations=None):
        # Input does not include absent vehicles. Cache catalogue separately.
        if catalogue.membership.size(1) != users.size(1):
            raise ValueError("catalogue mismatch")
        present = torch.ones(users.shape[:2], device=users.device, dtype=torch.bool)
        h, pool = self.encoder(users, present, relations)
        m = catalogue.membership.to(dtype=h.dtype)
        count = m.sum(1)
        means = torch.einsum("nks,bkd->bnsd", m, h) / count.clamp_min(1)[None, :, :, None]
        x = torch.cat((pool[:, None].expand(-1, m.size(0), -1), means.flatten(2),
                       count[None].expand(h.size(0), -1, -1)/5.), -1)
        allow = torch.bincount(catalogue.family, minlength=4) > 0
        family = self.family(pool).masked_fill(~allow, -torch.inf)
        return family, self.value(pool).squeeze(-1), h, x

    def groups(self, x, family_id, catalogue):
        # Normalized only inside the family selected in the preceding action.
        ok = catalogue.family[None, :] == family_id[:, None]
        return self.group(x).squeeze(-1).masked_fill(~ok, -torch.inf)

    def fractions(self, x, group_id, catalogue):
        rows = torch.arange(x.size(0), device=x.device)
        context = x[rows, group_id]
        mask = catalogue.power_mask[group_id]
        return self.power(context).masked_fill(~mask, -torch.inf), context

    def weights(self, context, h, alpha, private):
        """alpha is the chosen fraction, not its index. Only sample active heads.

        With one private user its relative weight is fixed at one. No extra
        action log probability is credited to a deterministic choice.
        """
        k = h.size(1)
        x = torch.cat([context[:, None].expand(-1, k, -1), h,
                       alpha[:, None, None].expand(-1, k, 1)], -1)
        return self.weight(x), private.bool() & (private.sum(1, keepdim=True) > 1)

    def packing(self, context, h, alpha, shares, limits):
        """[B,K+1] actual power shares and predicted block limits. Common first.

        Skip inactive streams. If the budget is one, half and full both send
        one tile, so half is masked. Discrete intents precede empty-stream repair.
        """
        nodes = torch.cat((torch.zeros_like(h[:, :1]), h), 1)
        n = nodes.size(1)
        x = torch.cat([context[:, None].expand(-1, n, -1), nodes,
                       alpha[:, None, None].expand(-1, n, 1), shares[..., None],
                       limits[..., None].to(h.dtype)/64.], -1)
        logits = self.fill(x)
        mask = torch.stack([torch.ones_like(limits, dtype=torch.bool),
                            limits > 1, limits > 0], -1)
        return logits.masked_fill(~mask, -torch.inf), (shares > 0) & (limits > 0)
