import torch
from torch import nn
from torch.nn import functional as F
from .schedule import TYPES, START, ENDURANCE, VOLUME, DEADLINE, SUPPLY_DISTANCE_SCALE
from .model import Schedule


class UATR(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = nn.ModuleList(nn.Linear(6, 64) for _ in range(2))
        self.encoders = nn.ModuleList(
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True),
                2,
                enable_nested_tensor=False,
            )
            for _ in range(2)
        )
        self.token = nn.Parameter(torch.zeros(1, 1, 64))
        self.actor = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, inputs):
        fleet, field = (layer(x.unsqueeze(0)) for layer, x in zip(self.inputs, inputs))
        fleet = self.encoders[0](torch.cat([fleet, self.token], 1))[0]
        field = self.encoders[1](field)[0, 0].expand(len(fleet), -1)
        joint = torch.cat([fleet, field], 1)
        return self.actor(joint[:-1]).flatten(), self.critic(joint[-1]).squeeze()


def state(points, p, sol):
    fleet = []
    for kind, u in zip(TYPES, sol.fleet):
        last = u.path[-1] if u.path else None
        origin = points[last.id] if last else None
        x, y = (origin.x, origin.y) if origin else START
        fleet.append(
            [
                kind,
                u.endurance / ENDURANCE,
                u.volume / VOLUME,
                1 - (last.end if last else 0) / DEADLINE,
                x / 2200,
                y / 2200,
            ]
        )
    visited = {q.id for q in sol.seq}
    field = []
    for j in (p.id, *p.related):
        q = points[j]
        code = sum(1 << k for k in q.types)
        field.append(
            [int(j in visited), code / 3, q.x / 2200, q.y / 2200,
             q.distance / SUPPLY_DISTANCE_SCALE, q.area / 90000]
        )
    return tuple(torch.tensor(x, dtype=torch.float32) for x in (fleet, field))


def train_elites(model, opt, points, elites, discount_gamma=0.8):
    model.train()
    for elite in elites:
        prefix = Schedule()
        trajectory = []
        for p in elite.seq:
            trajectory.append((state(points, p, prefix), p))
            if not prefix.assign(p, p.assigned, points):
                raise ValueError("Elite replay failed")
        next_value = 0.0
        for inputs, p in reversed(trajectory):
            logits, value = model(inputs)
            labels = torch.zeros_like(logits)
            labels[list(p.assigned)] = 1
            allowed = [k for k, t in enumerate(TYPES) if t in p.types]
            delta = p.area / 1000 + discount_gamma * next_value - value
            loss = delta.square() + delta.detach() * F.binary_cross_entropy_with_logits(
                logits[allowed], labels[allowed]
            )
            next_value = value.detach()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    model.eval()
