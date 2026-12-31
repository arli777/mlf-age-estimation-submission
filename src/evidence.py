"""What the outputs of the heads say about the age of the query, row by row (numpy).

Ages are whole years a = 0..100.  A row has a query and references j with known ages y_j; m is their mean.
"""
import numpy as np

AG = np.arange(101)
DB = np.arange(-30, 31)                                     # age differences of the pair heads
PAIRS = [(j, k) for j in range(5) for k in range(j + 1, 5)]
RHO = 0.75                                                  # share of a pair's error that comes from the query photo
SHIFTS = np.arange(-15, 16, dtype=np.float32)               # b: how many years older or younger a person looks


def possible(m):
    """task rule: the query is within 15 years of the mean reference age and 15 to 84 years old"""
    return (AG[None] - m[:, None] >= -15.5) & (AG[None] - m[:, None] < 15.5) & (AG[None] >= 15) & (AG[None] <= 84)


def median(P):
    return (np.cumsum(P, 1) >= 0.5).argmax(1)


def smooth(log_p, sigma):
    """Gaussian smoothing of log p(age | photo) over the ages, then normalised again"""
    r = int(4 * sigma) + 1
    k = np.arange(-r, r + 1); ker = np.exp(-k ** 2 / (2 * sigma ** 2)); ker /= ker.sum()
    pad = np.concatenate([log_p[:, r:0:-1], log_p, log_p[:, -2:-r - 2:-1]], 1)
    out = np.zeros_like(log_p)
    for j, kj in enumerate(ker):
        out += kj * pad[:, j:j + log_p.shape[1]]
    return out - np.logaddexp.reduce(out, axis=1, keepdims=True)


def person_model(rows, log_p, log_prior, alpha, tau):
    """Bayes (https://en.wikipedia.org/wiki/Bayes%27_theorem): a person looks b years older or younger than they are,
    b ~ N(0, tau^2).  The references with known ages give p(b); the query's age follows from its own photo and p(b).
    log_p: head 1's smoothed log p(age | photo) of every photo -> p(age of the query) [N, 101]"""
    L = alpha * (log_p - log_prior)
    out = np.zeros((len(rows["q"]), 101), np.float32)
    seen_as = np.clip(np.round(AG[:, None] + SHIFTS[None]), 0, 100).astype(int)          # [101, 31]
    for s in range(0, len(out), 2048):
        q, R, Y, M, m = (rows[k][s:s + 2048] for k in ("q", "R", "Y", "M", "m"))
        look = np.clip(np.round(Y[:, :, None] + SHIFTS), 0, 100).astype(int)              # [c, 5, 31]
        pb = (np.take_along_axis(L[R], look, 2) * M[:, :, None]).sum(1) - SHIFTS ** 2 / (2 * tau ** 2)
        pb -= np.logaddexp.reduce(pb, axis=1)[:, None]
        la = np.logaddexp.reduce(L[q][:, seen_as] + pb[:, None], axis=2)
        la = np.where(possible(m), la, -np.inf)
        p = np.exp(la - la.max(1, keepdims=True))
        out[s:s + 2048] = p / p.sum(1, keepdims=True)
    return out


def pair_evidence(PQ, rows, log_gap):
    """sum_j [log p_j(a - y_j) - log prior(a - y_j)] / (1 + (n - 1) rho) for a = 0..100; PQ [N, 5, 61]"""
    Y, M, n = rows["Y"], rows["M"], rows["M"].sum(1)
    E = np.zeros((len(Y), 101))
    for j in range(5):
        d = AG[None] - Y[:, j:j + 1]
        k = np.clip(d + 30, 0, 60).astype(int)
        lp = np.log(np.take_along_axis(PQ[:, j], k, 1) + 1e-6) - log_gap[k]
        E += np.where(np.abs(d) <= 30, lp, np.log(1e-6)) * M[:, j:j + 1]
    return (E / (1 + (n - 1) * RHO)[:, None]).astype(np.float32)


def pair_summary(PQ, PR, rows, P0, edge_var):
    """for the small row model: a Gaussian around the mean of the pairs' estimates (G) and 12 numbers that describe the
    row (Z).  PQ [N, 5, 61] query -> reference, PR [N, 10, 61] reference -> reference (their true difference is known)"""
    Y, M, m = rows["Y"], rows["M"], rows["m"]; n = M.sum(1)
    MR = np.stack([M[:, j] & M[:, k] for j, k in PAIRS], 1)
    DY = np.stack([Y[:, j] - Y[:, k] for j, k in PAIRS], 1)
    est, DR = Y + (PQ * DB).sum(2), (PR * DB).sum(2)
    ahat = (est * M).sum(1) / n
    G = -(AG[None] - ahat[:, None]) ** 2 / (2 * edge_var * (RHO + (1 - RHO) / n))[:, None]
    P0 = P0.astype(np.float64); e0 = (P0 * AG).sum(1); sd0 = np.sqrt((P0 * (AG - e0[:, None]) ** 2).sum(1))
    sd_est = np.sqrt((((est - ahat[:, None]) ** 2) * M).sum(1) / n)
    v = (((DY - DR) ** 2) * MR).sum(1) / MR.sum(1)
    spread = np.where(M, Y, -np.inf).max(1) - np.where(M, Y, np.inf).min(1)
    Z = np.stack([ahat - m, np.abs(ahat - m), e0 - m, np.abs(e0 - m), ahat - e0, np.abs(ahat - e0), n - 4.0,
                  np.log(v + 1), sd_est, sd0, (m - 40) / 15, spread], 1)
    return G.astype(np.float32), Z.astype(np.float32)


def reference_descriptors(rows, log_p, PQ2, PQ3, PR2, PR3):
    """for the small row model: 12 numbers per reference that say how far it can be trusted [N, 5, 12]"""
    Y, M, m, R = rows["Y"], rows["M"], rows["m"], rows["R"]; n = M.sum(1); N = len(Y)
    MR = np.stack([M[:, j] & M[:, k] for j, k in PAIRS], 1)
    DY = np.stack([Y[:, j] - Y[:, k] for j, k in PAIRS], 1)
    res2, res3 = (np.abs((P * DB).sum(2) - DY) * MR for P in (PR2, PR3))
    r2, r2max, r3, cnt = (np.zeros((N, 5)) for _ in range(4))
    for p, (j, k) in enumerate(PAIRS):
        for i in (j, k):
            r2[:, i] += res2[:, p]; r3[:, i] += res3[:, p]; cnt[:, i] += MR[:, p]
            r2max[:, i] = np.maximum(r2max[:, i], res2[:, p])
    r2, r3 = r2 / np.maximum(cnt, 1), r3 / np.maximum(cnt, 1)
    sd = lambda P, grid, mean: np.sqrt((P * (grid - mean[..., None]) ** 2).sum(2))  # noqa: E731
    P1 = np.exp(log_p[R]); e1, e2, e3 = (P1 * AG).sum(2), (PQ2 * DB).sum(2), (PQ3 * DB).sum(2)
    im2, im3 = Y + e2, Y + e3
    mean2, mean3 = (im2 * M).sum(1) / n, (im3 * M).sum(1) / n
    RD = np.stack([(Y - m[:, None]) / 10, (e1 - Y) / 5, sd(P1, AG, e1) / 5, r2 / 5, r2max / 5, r3 / 5, sd(PQ2, DB, e2) / 5,
                   sd(PQ3, DB, e3) / 5, (im2 - mean2[:, None]) / 5, (im3 - mean3[:, None]) / 5, (im2 - im3) / 5,
                   np.repeat(n[:, None] - 4, 5, 1)], 2)
    return (RD * M[..., None]).astype(np.float32)


def combine(pieces, weights, m):
    """log p(a | row) = sum_k w_k piece_k(a) over the possible ages; the prediction is the median"""
    W = possible(m)
    lp = np.where(W, sum(w * np.maximum(p, -60).astype(np.float64) for w, p in zip(weights, pieces)), -1e9)
    P = np.exp(lp - lp.max(1, keepdims=True))
    return median(P / P.sum(1, keepdims=True)).astype(float)
