"""Age of the query person in every row of the competition: competition data + saved weights -> the two submission files.
Nothing is trained or fitted here, and every row is predicted from its own photos and reference ages only.

    python predict.py --data data --out predictions              all rows
    python predict.py --data data --out predictions --rows 500   only the first 500 rows (a quick check)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from evidence import PAIRS, combine, pair_evidence, pair_summary, person_model, possible, reference_descriptors, smooth  # noqa: E402
from networks import PairNetwork, RowNetwork, age_code, answers, body_maps, normalise, row_logits  # noqa: E402
from networks import pair_evidence as pair_evidence_t  # noqa: E402
from small_row_model import SmallRowModel  # noqa: E402

T0 = time.time()


def log(*s):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *s, flush=True)


# ------------------------------------------------------------------------------------------------ data
def load_rows(folder, limit):
    """rows as arrays: q [N] the query photo, R / Y / M [N, 5] the reference photos, their ages, present or not"""
    q = pd.read_csv(os.path.join(folder, "queries.csv"), dtype={"row_id": str, "image": str})
    q = q.iloc[:limit] if limit else q
    r = pd.read_csv(os.path.join(folder, "references.csv"), dtype={"row_id": str, "image": str})
    r = r[r.row_id.isin(set(q.row_id))]
    names = sorted(set(q.image) | set(r.image)); idx = {n: i for i, n in enumerate(names)}
    row = pd.Series(np.arange(len(q)), index=q.row_id.values).loc[r.row_id.values].values
    N = len(q); R, Y, M = np.zeros((N, 5), np.int64), np.zeros((N, 5)), np.zeros((N, 5), bool)
    R[row, r.slot.values] = [idx[n] for n in r.image]; Y[row, r.slot.values] = r.age.values; M[row, r.slot.values] = True
    return names, dict(row_id=q.row_id.values, q=np.array([idx[n] for n in q.image]), R=R, Y=Y, M=M, m=(Y * M).sum(1) / M.sum(1))


def load_photo(file):
    with Image.open(file) as im:
        return np.asarray(im.convert("RGB"))


def batches(X, dev, size=512):
    for s in range(0, len(X), size):
        yield torch.from_numpy(X[s:s + size]).to(dev).permute(0, 3, 1, 2).float() / 255


def half_precision(dev):                                    # on the GPU the networks run in 16 bits, as for the submissions
    return torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda")


def load_net(net, name, dev):
    net.load_state_dict(torch.load(os.path.join(HERE, "weights", name), map_location="cpu", weights_only=True))
    return net.to(dev).eval()


# ------------------------------------------------------------------------------------------------ 1. the pair network
@torch.no_grad()
def pair_network(rows, X, cfg, dev):
    """every photo and its mirror image -> features and head 1; every pair of photos of a row -> heads 2b and 3b"""
    net, F_, LP = load_net(PairNetwork(), "pair_network.pt", dev), [], []
    for x in batches(X, dev):
        x = normalise(x)
        with half_precision(dev):
            f = [body_maps(net.body, v)[0].float() for v in (x, x.flip(-1))]
            p = sum((net.lin(v) + net.mlp1(v)).softmax(1) for v in f) / 2
        F_.append(torch.stack(f, 1).half()); LP.append(p.clamp_min(1e-8).log().float().cpu())
    F_, LP = torch.cat(F_), torch.cat(LP).numpy()

    def pairs(head, A, B, yB=None):                         # p(age of A - age of B = d), d = -30..30, mean of both mirror versions
        out = []
        for s in range(0, len(A), 32768):
            fa, fb = F_[torch.from_numpy(A[s:s + 32768]).to(dev)].float(), F_[torch.from_numpy(B[s:s + 32768]).to(dev)].float()
            extra = [] if yB is None else [age_code(torch.from_numpy(yB[s:s + 32768].astype(np.float32)).to(dev))]
            acc = 0
            for v in (0, 1):
                with half_precision(dev):
                    acc = acc + head(torch.cat([fa[:, v], fb[:, v], *extra], 1)).float().softmax(1) / 2
            out.append(acc.cpu())
        return torch.cat(out).numpy()

    N, R, Y = len(rows["q"]), rows["R"], rows["Y"]
    q = np.repeat(rows["q"], 5)
    A, B = (np.stack([R[:, p[i]] for p in PAIRS], 1).reshape(-1) for i in (0, 1))
    yA, yB = (np.stack([Y[:, p[i]] for p in PAIRS], 1).reshape(-1) for i in (0, 1))
    PQ2 = pairs(net.head2b, q, R.reshape(-1)).reshape(N, 5, 61)
    PQ3 = pairs(net.head3b, q, R.reshape(-1), Y.reshape(-1)).reshape(N, 5, 61)
    PR2 = ((pairs(net.head2b, A, B) + pairs(net.head2b, B, A)[:, ::-1]) / 2).reshape(N, 10, 61)
    PR3 = ((pairs(net.head3b, A, B, yB) + pairs(net.head3b, B, A, yA)[:, ::-1]) / 2).reshape(N, 10, 61)
    P0 = person_model(rows, smooth(LP, cfg["person_model"]["sigma"]), cfg["log_age_prior"], cfg["person_model"]["alpha"], cfg["person_model"]["tau"])
    with np.errstate(divide="ignore"):
        logP0 = np.log(P0.astype(np.float64)).astype(np.float32)
    G, Z3 = pair_summary(PQ3, PR3, rows, P0, cfg["edge_variance"]["head3b"])
    _, Z2 = pair_summary(PQ2, PR2, rows, P0, cfg["edge_variance"]["head2b"])
    return dict(P0=logP0, E2=pair_evidence(PQ2, rows, cfg["log_gap_prior"]), E3=pair_evidence(PQ3, rows, cfg["log_gap_prior"]), G=G, Z2=Z2, Z3=Z3,
                PQ2=PQ2, PQ3=PQ3, RD=reference_descriptors(rows, LP, PQ2, PQ3, PR2, PR3), Q=LP[rows["q"]])


@torch.no_grad()
def small_row_model(rows, e, cfg, dev):
    net = load_net(SmallRowModel(), "small_row_model.pt", dev)
    W = possible(rows["m"])
    b = {k: e[k] for k in ("G", "E2", "E3", "Q", "Z2", "Z3", "PQ2", "PQ3", "RD")}
    b.update(P0=np.where(W, np.maximum(e["P0"], -60), 0), Y=rows["Y"], m=rows["m"])
    # these three were stored in 16 bits when the model was trained
    b = {k: (v.astype(np.float16) if k in ("PQ2", "PQ3", "Q") else v).astype(np.float32) for k, v in b.items()}
    b.update(W=W, M=rows["M"]); gap = torch.tensor(cfg["log_gap_prior"], device=dev).float(); out = []
    for s in range(0, len(W), 4096):
        out.append(net({k: torch.from_numpy(v[s:s + 4096]).to(dev) for k, v in b.items()}, gap).cpu())
    return torch.cat(out).numpy().astype(float)


# ------------------------------------------------------------------------------------------------ 2. the two row networks
def views():
    """8 versions of every photo: original and mirrored; shifted by 2 pixels; zoomed by 1.07 and 0.94"""
    def move(dx, dy, zoom):
        return lambda x: TF.affine(x, 0.0, [dx, dy], zoom, 0, interpolation=TF.InterpolationMode.BILINEAR)
    return [(None, False), (None, True), (move(2, 2, 1.0), False), (move(-2, 2, 1.0), True), (move(-2, -2, 1.0), False),
            (move(2, -2, 1.0), True), (move(0, 0, 1.07), False), (move(0, 0, 0.94), True)]


@torch.no_grad()
def row_network(rows, X, name, cfg, dev):
    """-> LR: the row attention's log p(a | row), E2: its own head 2b, P0: the person model on its own head 1"""
    net, V, N = load_net(RowNetwork(), name, dev), views(), len(rows["q"])
    gap = torch.tensor(cfg["log_gap_prior"], device=dev).float()
    row, p2, p1 = torch.zeros(N, 33), torch.zeros(N, 5, 61), 0
    q, R, Y, M, m = (torch.from_numpy(rows[k]) for k in ("q", "R", "Y", "M", "m")); Y, m = Y.float(), m.float()
    for v, (move, mirrored) in enumerate(V):
        F_, P1, T = [], [], torch.empty(len(X), 65, 256, dtype=torch.float16)      # T is large, so it stays in main memory
        for x in batches(X, dev):
            x = move(x) if move else x
            x = normalise(x.flip(-1) if mirrored else x)
            with half_precision(dev):
                f, l3, l4 = body_maps(net.body, x)
                s = 512 * len(F_); T[s:s + 512] = net.row.tokens(f, l3, l4, mirrored).half().cpu()
                P1.append((net.lin(f) + net.mlp1(f)).float().softmax(1).cpu())
            F_.append(f.half())
        F_, p1 = torch.cat(F_), p1 + torch.cat(P1) / len(V)
        for s in range(0, N, 256):
            qs, Rs = q[s:s + 256], R[s:s + 256]
            fq, fr = F_[qs.to(dev)].float(), F_[Rs.to(dev)].float()
            with half_precision(dev):
                z = net.head2b(torch.cat([fq[:, None].expand_as(fr), fr], 2))
                lg = row_logits(net.row, z, T[qs].to(dev).float(), T[Rs].to(dev).float(), *(t[s:s + 256].to(dev) for t in (Y, M, m)), gap)
            row[s:s + 256] += lg.float().softmax(1).cpu() / len(V)
            p2[s:s + 256] += z.float().softmax(-1).cpu() / len(V)
        log(f"{name}: view {v + 1} of {len(V)}")
    r, a, ok = answers(m)
    ev = pair_evidence_t((p2 + 1e-9).log(), Y, M, a, gap.cpu())
    ev = ev - ev.masked_fill(~ok, -1e9).max(1, keepdim=True).values

    def by_age(t):                                          # 33 ages around r -> the ages 0..100
        out = np.full((N, 101), -60.0, np.float32); i, j = np.nonzero(ok.numpy()); out[i, a.numpy()[i, j].astype(int)] = t.numpy()[i, j]
        return out

    P0 = person_model(rows, smooth(p1.clamp_min(1e-8).log().numpy(), cfg["person_model"]["sigma"]), cfg["log_age_prior"], cfg["person_model"]["alpha"],
                      cfg["person_model"]["tau"])
    with np.errstate(divide="ignore"):
        return dict(LR=by_age((row + 1e-9).log()), E2=by_age(ev), P0=np.maximum(np.log(P0.astype(np.float64)), -60).astype(np.float32))


# ------------------------------------------------------------------------------------------------ 3. put together
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with queries.csv, references.csv and images/")
    ap.add_argument("--out", default="predictions", help="where to write submission_18.csv and submission_19.csv")
    ap.add_argument("--rows", type=int, default=0, help="only the first rows (0 = all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes that read the photos")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "settings.json")))
    cfg["log_age_prior"], cfg["log_gap_prior"] = np.array(cfg["log_age_prior"], np.float32), np.array(cfg["log_gap_prior"])
    names, rows = load_rows(a.data, a.rows)
    with Pool(a.workers) as pool:
        X = np.stack(pool.map(load_photo, [os.path.join(a.data, "images", n + ".jpg") for n in names], chunksize=64))
    log(f"{len(rows['q']):,} rows, {len(names):,} photos, on {a.device}")

    old = pair_network(rows, X, cfg, a.device)
    small = small_row_model(rows, old, cfg, a.device)
    log("pair network and small row model done")
    n1, n2 = (row_network(rows, X, f"row_network_{i}.pt", cfg, a.device) for i in (1, 2))
    pieces = {**{k + "_1": v for k, v in n1.items()}, **{k + "_2": v for k, v in n2.items()}, "E3": old["E3"], "E2": old["E2"], "P0": old["P0"]}
    combined = {c: combine([pieces[k] for k in w], list(w.values()), rows["m"]) for c, w in cfg["combiners"].items()}

    os.makedirs(a.out, exist_ok=True)
    for name, parts in cfg["submissions"].items():          # a submission is the plain mean of its parts
        pred = np.mean([small if p == "small_row_model" else combined[p] for p in parts], 0)
        pd.DataFrame({"row_id": rows["row_id"], "pred_age": pred}).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        log("wrote", os.path.join(a.out, f"{name}.csv"))
