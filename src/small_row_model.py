"""The small row model (half of both final predictions).  It adds up the evidence of the person model and of the two
pair heads with weights that depend on the row, trusts some references more than others, and corrects the result along
the ages with a small 1-D convolution (https://en.wikipedia.org/wiki/Convolutional_neural_network)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RHO = 0.75


def curve(x, W):
    """shifted to maximum 0 over the possible ages, clipped at -20, divided by 10; 0 elsewhere"""
    mx = x.masked_fill(~W, -1e9).max(1, keepdim=True).values
    return torch.where(W, (x - mx).clamp(-20, 0) / 10, torch.zeros_like(x))


class SmallRowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(24)); self.register_buffer("sd", torch.ones(24))
        self.b1 = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 4))
        self.rel = nn.Sequential(nn.Linear(28, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 2))
        self.film = nn.Sequential(nn.Linear(40, 32), nn.GELU(), nn.Linear(32, 18))
        self.conv = nn.Sequential(nn.Conv1d(9, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 1, 1))

    def forward(self, b, log_gap):
        """b: P0, G, E3, E2, Q [B, 101]; Z3, Z2 [B, 12]; PQ3, PQ2 [B, 5, 61]; RD [B, 5, 12]; Y, M [B, 5]; W [B, 101]; m [B]"""
        M, Y, B = b["M"], b["Y"], len(b["m"])
        n = M.sum(1).float()
        idx = (torch.floor(b["m"]).long()[:, None] + torch.arange(-16, 17, device=M.device)[None]).clamp(0, 100)      # 33 ages
        P0, G, Q, W = (b[k].gather(1, idx) for k in ("P0", "G", "Q", "W"))
        k = idx[:, None] - Y[:, :, None].round().long()
        inside, k = (k.abs() <= 30) & M[:, :, None], (k + 30).clamp(0, 60)

        def per_reference(PQ):
            lp = torch.log(PQ.gather(2, k) + 1e-6) - log_gap[k]
            return torch.where(inside, lp, torch.where(M[:, :, None], torch.full_like(lp, math.log(1e-6)), torch.zeros_like(lp)))

        H = [per_reference(b["PQ3"]), per_reference(b["PQ2"])]
        Z = (torch.cat([b["Z3"], b["Z2"]], 1) - self.mu) / self.sd
        w = F.softplus(self.b1(Z))                                                       # weights of this row
        # the 16 zeros below stand for photo features, which the trained model was given as zeros
        u = self.rel(torch.cat([b["RD"], torch.zeros(B, 5, 16, device=M.device)], 2)).clamp(-3, 3) * M[..., None]
        logit = w[:, :1] * P0 + w[:, 1:2] * G
        chans = [curve(P0, W), curve(G, W), curve(Q, W)]
        for i, E in enumerate(("E3", "E2")):                                             # e^u: trust in each reference
            e = b[E].gather(1, idx) + ((torch.exp(u[..., i]) - 1)[..., None] * H[i]).sum(1) / (1 + (n - 1) * RHO)[:, None]
            logit = logit + w[:, 2 + i:3 + i] * e
            chans.append(curve(e, W))
        h, present = H[0], M[:, :, None]
        sd = ((h - (h * present).sum(1, keepdim=True) / n[:, None, None]) ** 2 * present).sum(1).div(n[:, None]).sqrt()
        chans += [curve(h.masked_fill(~present, -1e9).max(1).values, W), torch.where(W, sd.clamp(max=20) / 10, torch.zeros_like(G)),
                  (idx.float() - b["m"][:, None]) / 15, W.float()]
        fs = self.film(torch.cat([Z, torch.zeros(B, 16, device=M.device)], 1)).view(B, 2, 9, 1)
        x = torch.stack(chans, 1) * (1 + fs[:, 0]) + fs[:, 1]
        P = (logit + self.conv(x).squeeze(1)).masked_fill(~W, -1e9).softmax(1)
        return idx.gather(1, (P.cumsum(1) >= 0.5).float().argmax(1, keepdim=True)).squeeze(1)              # median
