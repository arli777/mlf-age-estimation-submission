"""The networks: a ResNet-50 that reads one photo, heads that compare two photos, and the row network that reads all
photos of a row at once.  Only the forward pass; the trained weights are in weights/.

https://en.wikipedia.org/wiki/Residual_neural_network
https://en.wikipedia.org/wiki/Attention_(machine_learning)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

NB = 33                                   # the row network answers a = r - 16 .. r + 16, r = rounded mean reference age
RHO = 0.75                                # share of a pair's error that comes from the query photo


def normalise(x):
    mean, std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return (x - torch.tensor(mean, device=x.device).view(1, 3, 1, 1)) / torch.tensor(std, device=x.device).view(1, 3, 1, 1)


def body():
    """ResNet-50 for 64x64 photos: 3x3 first layer with stride 1, no max-pool, no classifier"""
    m = resnet50(weights=None)
    m.conv1, m.maxpool, m.fc = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False), nn.Identity(), nn.Identity()
    return m


def body_maps(m, x):
    """the pooled feature [B, 2048] and the maps of layers 3 and 4"""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    l3 = m.layer3(m.layer2(m.layer1(x)))
    l4 = m.layer4(l3)
    return torch.flatten(m.avgpool(l4), 1), l3, l4


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, o))


def age_code(y):
    """a known age as 21 Gaussian bumps (centres 0, 5, .., 100, width 5)"""
    c = torch.arange(0, 101, 5, device=y.device).float()
    return torch.exp(-((y.float()[:, None] - c[None]) ** 2) / (2 * 5.0 ** 2))


class PairNetwork(nn.Module):
    """head 1: p(age | photo); head 2b: p(age difference | two photos); head 3b: the same, given the reference's age"""

    def __init__(self):
        super().__init__()
        self.body, self.lin, self.mlp1 = body(), nn.Linear(2048, 101), mlp(2048, 101)
        self.head2b, self.head3b = mlp(4096, 61), mlp(4096 + 21, 61)


class Attend(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.nq, self.nm, self.att = nn.LayerNorm(d), nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, x, mem=None, pad=None):
        q = self.nq(x); m = q if mem is None else self.nm(mem)
        return x + self.att(q, m, m, key_padding_mask=pad, need_weights=False)[0]


class FF(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d), nn.Dropout(0.1))

    def forward(self, x):
        return x + self.f(x)


class RowAttention(nn.Module):
    """The query's tokens attend to the tokens of all references.  Every photo gives 1 pooled token and 8x8 position
    tokens; a reference also carries its age relative to r.  Output: 33 numbers, one per possible age of the query."""

    def __init__(self, d=256, heads=8, layers=2):
        super().__init__()
        self.r4 = nn.Sequential(nn.Conv2d(2048, 192, 1), nn.GroupNorm(8, 192))
        self.r3 = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(1024, d - 192, 1), nn.GroupNorm(4, d - 192))
        self.glob = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d))
        self.pos, self.role = nn.Parameter(torch.zeros(65, d)), nn.Parameter(torch.zeros(2, d))
        self.age = nn.Linear(13, d)
        self.ctx, self.ctx_ff = Attend(d, heads), FF(d)
        self.cross, self.self_ = (nn.ModuleList(Attend(d, heads) for _ in range(layers)) for _ in range(2))
        self.ff = nn.ModuleList(FF(d) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, NB))
        self.w = nn.Parameter(torch.zeros(()))                      # softplus(w) = weight of head 2b's evidence

    def tokens(self, f, l3, l4, mirrored):
        """[P, 65, d]; the maps of mirrored photos are turned back, so a position always means the same place"""
        if mirrored:
            l3, l4 = l3.flip(-1), l4.flip(-1)
        u = torch.cat([self.r4(l4), self.r3(l3)], 1).flatten(2).transpose(1, 2)
        return torch.cat([self.glob(f)[:, None], u], 1)

    def forward(self, tq, tr, M, dy):
        """tq [B, 65, d] query, tr [B, 5, 65, d] references, M [B, 5] reference present, dy [B, 5] its age - r"""
        B, d = len(tq), tq.shape[-1]
        c = torch.arange(-12, 13, 2, device=dy.device).float()
        code = torch.exp(-((dy.float()[..., None] - c) ** 2) / (2 * 2.0 ** 2))
        q = tq + self.pos + self.role[0]
        r = tr + self.pos + self.role[1] + self.age(code)[:, :, None]
        g = self.ctx_ff(self.ctx(r[:, :, 0], pad=~M))               # the references look at each other first
        mem = torch.cat([g[:, :, None], r[:, :, 1:] + (g - r[:, :, 0])[:, :, None]], 2).reshape(B, 5 * 65, d)
        pad = (~M)[:, :, None].expand(B, 5, 65).reshape(B, -1)
        for cross, self_, ff in zip(self.cross, self.self_, self.ff):
            q = ff(self_(cross(q, mem, pad)))
        return self.out(torch.cat([q[:, 0], q[:, 1:].mean(1)], 1))


class RowNetwork(nn.Module):
    """backbone, head 1, head 2b and the row attention, trained together"""

    def __init__(self):
        super().__init__()
        self.body, self.lin, self.mlp1 = body(), nn.Linear(2048, 101), mlp(2048, 101)
        self.head2b, self.row = mlp(4096, 61), RowAttention()


def answers(m):
    """the 33 ages around the mean reference age m, and which of them are possible (task rule: within 15 years, 15..84)"""
    r = torch.round(m)
    a = r[:, None] + torch.arange(-16, 17, device=m.device)[None]
    return r, a, (a - m[:, None] >= -15.5) & (a - m[:, None] < 15.5) & (a >= 15) & (a <= 84)


def pair_evidence(log_p, Y, M, a, log_gap):
    """head 2b's evidence for every age a: the sum over the references of log p(a - y_j) - log prior(a - y_j)"""
    k = (a[:, None] - Y[:, :, None] + 30).clamp(0, 60).long()
    n = M.sum(1).float()
    return ((log_p - log_gap).gather(2, k) * M[:, :, None]).sum(1) / (1 + (n - 1) * RHO)[:, None]


def row_logits(net, z2b, tq, tr, Y, M, m, log_gap):
    r, a, possible = answers(m)
    ev = pair_evidence(z2b.float().log_softmax(-1), Y, M, a, log_gap)
    out = net(tq, tr, M, (Y - r[:, None]) * M)
    return (F.softplus(net.w) * ev + out.float()).masked_fill(~possible, -1e4)
