#!/usr/bin/env python
"""S0c: one residual width for the whole network, rank allocated globally. See EXP-JOURNAL.md (S0b, S0c).

S0b found that narrowing the residual side (in one shared, absorbable rotation) before a Gram-weighted
rank factorisation beats DataSVD at low budgets, but it had two flaws:
  * the residual fraction rho was chosen PER LAYER (a real network has ONE residual width), and
  * rho could only be 0.4 or 0.7, so rho = 1.0 (which is exactly DataSVD) was never allowed.
S0c fixes both:
  * For every global rho in RHOS, every layer is narrowed to the same rho (readers: input columns,
    writers: output rows, in the shared pooled-PCA basis; dropped reader inputs are compensated by
    least squares as in S0b) and then factorised at a grid of ranks -> an error curve per layer.
  * rho = 1.0 is DataSVD (rank error is invariant under the rotation): it is the baseline and is
    computed by the same code path. A check against an independent DataSVD is printed.
  * Ranks are allocated across layers in two ways at the same total budget:
      uniform: every layer gets budget * m * n parameters (as in S0/S0b);
      global:  minimise the sum of per-layer relative TRAIN errors subject to the total parameter
               budget (Lagrangian sweep + greedy fill; never worse than uniform on train).
  * The best rho < 1 is chosen by TRAIN error; its HELD-OUT error is what counts.
Gate (pre-registered, journal S0c): GO to S1 if, for TinyLlama under the global allocation, the best
rho < 1 lowers mean held-out error by >= 3% relative to rho = 1.0 at each of budgets 0.05, 0.10, 0.20.

Outputs in --out: curves.jsonl (per layer x rho x rank), alloc.jsonl (chosen rank per layer for every
(scheme, rho, budget), reusable by S1), summary.md, config.json.

Python 3.9 compatible.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch

from diagnostics import BUDGETS, collect_grams, gar_rank, layer_meta, sym_eigh_desc, target_layers, weight_of
from diagnostics_shared import GF, gf_cached, pooled_rotations, reader_slice, role_of, rowerr, split_ids, wsvd

RHOS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]       # global residual kept fraction
CF = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35,
      0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]                     # per-layer cost grid (fraction of m n)
GATE_BUDGETS = (0.05, 0.1, 0.2)
GATE_GAIN = 0.03


# ----------------------------------------------------------------------------- residual rotation
def pooled_rotation_streaming(items, dev):
    """Same rotation as diagnostics_shared.pooled_rotations, but accumulated one layer at a time
    (items yields (role, w, s_tr) on the CPU), so the full model's Grams never sit on the GPU at once."""
    acc = {"reader": None, "writer": None}
    cnt = {"reader": 0, "writer": 0}
    for role, w, s in items:
        w, s = w.to(dev), s.to(dev)
        g = s.double() if role == "reader" else (w @ s @ w.T).double()
        g = g / g.trace()
        acc[role] = g if acc[role] is None else acc[role] + g
        cnt[role] += 1
    parts = [acc[k] / cnt[k] for k in ("reader", "writer") if cnt[k]]
    g_res = sum(parts) / len(parts)
    _, evecs = sym_eigh_desc(g_res)
    return evecs.T.float().contiguous(), g_res.shape[0]


# ----------------------------------------------------------------------------- curves
def rank_grid(mo, ki, mn):
    """Ranks of a mo x ki factorisation whose cost r (mo + ki - r) fits the CF grid of m n."""
    rs = {min(mo, ki)}
    for c in CF:
        r = gar_rank(mo, ki, c * mn)
        if r * (mo + ki - r) <= c * mn * (1 + 1e-6):
            rs.add(r)
    return sorted(rs)


_GF = {}


def gf_block(sp, k):
    """GF of the leading k x k block, cached (q/k/v and gate/up share the same input Gram)."""
    key = (sp.shape[0], k, round(float(sp.trace()), 4), round(float(sp[0, 1]), 6), round(float(sp[-1, -2]), 6))
    if key not in _GF:
        if len(_GF) > 32:
            _GF.clear()
        _GF[key] = GF(sp[:k, :k])
    return _GF[key]


def reader_curve(wp, sp_tr, sp_te, rho, den_tr, den_te):
    """wp, sp_*: weight and Grams already in the shared basis. Returns [(r, k, cost, etr, ete)]."""
    m, n = wp.shape
    k = max(1, min(n, round(rho * n)))
    _, ws = reader_slice(wp, sp_tr, k)
    gfs = gf_block(sp_tr, k)
    u, s, vh = wsvd(ws, gfs)
    vs = (vh.double() @ gfs.Sinv).float()          # L_r = (U_r s_r) @ vs[:r]
    out = []
    for r in rank_grid(m, k, m * n):
        ep = wp.clone()
        ep[:, :k] -= (u[:, :r] * s[:r]) @ vs[:r]
        out.append((r, k, r * (m + k - r), float(rowerr(ep, sp_tr).sum()) / den_tr,
                    float(rowerr(ep, sp_te).sum()) / den_te))
    return out


def writer_curve(wp, s_tr, s_te, gf, rho, den_tr, den_te):
    """wp = rot @ w (output side rotated); s_*: input Grams (hidden side, not rotated)."""
    m, n = wp.shape
    ko = max(1, min(m, round(rho * m)))
    b = wp[:ko]
    u, s, vh = wsvd(b, gf)
    vs = (vh.double() @ gf.Sinv).float()
    out = []
    for r in rank_grid(ko, n, m * n):
        ep = wp.clone()
        ep[:ko] = b - (u[:, :r] * s[:r]) @ vs[:r]
        out.append((r, ko, r * (ko + n - r), float(rowerr(ep, s_tr).sum()) / den_tr,
                    float(rowerr(ep, s_te).sum()) / den_te))
    return out


def layer_curves(w, s_tr, s_te, role, rot, rhos):
    """{rho: [(r, k, cost, etr, ete), ...]} for one layer; errors relative to the dense layer."""
    den_tr, den_te = float(rowerr(w, s_tr).sum()), float(rowerr(w, s_te).sum())
    res = {}
    if role == "reader":
        wp, sp_tr, sp_te = w @ rot.T, rot @ s_tr @ rot.T, rot @ s_te @ rot.T
        for rho in rhos:
            res[rho] = reader_curve(wp, sp_tr, sp_te, rho, den_tr, den_te)
    else:
        wp, gf = rot @ w, gf_cached(s_tr)
        for rho in rhos:
            res[rho] = writer_curve(wp, s_tr, s_te, gf, rho, den_tr, den_te)
    return res


def datasvd_check(w, s_tr, curve_rho1, mn):
    """Max |difference| between the rho = 1 curve and an independent DataSVD in the original basis."""
    gf = gf_cached(s_tr)
    u, s, vh = wsvd(w, gf)
    vs = (vh.double() @ gf.Sinv).float()
    den = float(rowerr(w, s_tr).sum())
    worst = 0.0
    for r, _, _, etr, _ in curve_rho1[:: max(1, len(curve_rho1) // 4)]:
        e = w - (u[:, :r] * s[:r]) @ vs[:r]
        worst = max(worst, abs(float(rowerr(e, s_tr).sum()) / den - etr))
    return worst


# ----------------------------------------------------------------------------- allocation
def alloc_uniform(curves, mns, b):
    """Each layer: best train error with cost <= b m n. curves: list of [(cost, etr, ete)] per layer."""
    pick = []
    for pts, mn in zip(curves, mns):
        ok = [i for i, p in enumerate(pts) if p[0] <= b * mn * (1 + 1e-6)]
        if not ok:
            return None
        pick.append(min(ok, key=lambda i: pts[i][1]))
    return pick


def alloc_global(curves, mns, b):
    """Minimise sum of train errors s.t. sum cost <= b sum(m n). Lagrangian sweep, then greedy fill.
    Returns the better (on train) of this and the uniform allocation, so it is never worse than uniform."""
    cap = b * sum(mns) * (1 + 1e-9)

    def choose(lam):
        pick = [min(range(len(p)), key=lambda i: p[i][1] + lam * p[i][0]) for p in curves]
        return sum(c[i][0] for c, i in zip(curves, pick)), pick

    best = None
    if sum(p[0][0] for p in curves) <= cap:                  # the cheapest point of every layer fits
        hi = 1e-12
        while choose(hi)[0] > cap and hi < 1e6:
            hi *= 4
        tot, pick = choose(hi)
        if tot <= cap:
            lo = 0.0
            for _ in range(50):
                mid = (lo + hi) / 2
                t, p = choose(mid)
                if t <= cap:
                    hi, tot, pick = mid, t, p
                else:
                    lo = mid
            # greedy fill of the remaining budget: best error drop per extra parameter
            pick = list(pick)
            while True:
                left = cap - tot
                mv = None
                for li, (pts, i) in enumerate(zip(curves, pick)):
                    for j in range(i + 1, len(pts)):
                        dc = pts[j][0] - pts[i][0]
                        de = pts[i][1] - pts[j][1]
                        if dc <= left and de > 0 and (mv is None or de / max(dc, 1) > mv[0]):
                            mv = (de / max(dc, 1), li, j, dc)
                if mv is None:
                    break
                _, li, j, dc = mv
                pick[li] = j
                tot += dc
            best = pick
    uni = alloc_uniform(curves, mns, b)
    if best is None:
        return uni
    if uni is not None and sum(c[i][1] for c, i in zip(curves, uni)) < sum(c[i][1] for c, i in zip(curves, best)):
        return uni
    return best


def mean_err(curves, pick, col):
    return sum(c[i][col] for c, i in zip(curves, pick)) / len(curves)


# ----------------------------------------------------------------------------- analysis + summary
def analyse(layers_meta, curves_by_layer, out_dir, model_name):
    """layers_meta: [(name, type, m, n)], curves_by_layer: [{rho: [(r, k, cost, etr, ete)]}]."""
    mns = [m * n for _, _, m, n in layers_meta]
    res = {}                      # (scheme, rho, b) -> (train, test, pick)
    with open(os.path.join(out_dir, "alloc.jsonl"), "w") as f:
        for rho in RHOS:
            cur = [[(p[2], p[3], p[4]) for p in cb[rho]] for cb in curves_by_layer]
            for b in BUDGETS:
                for scheme, fn in (("uniform", alloc_uniform), ("global", alloc_global)):
                    pick = fn(cur, mns, b)
                    if pick is None:
                        continue
                    res[(scheme, rho, b)] = (mean_err(cur, pick, 1), mean_err(cur, pick, 2), pick)
                    f.write(json.dumps(dict(scheme=scheme, rho=rho, budget=b,
                                            cost_frac=sum(cur[i][j][0] for i, j in enumerate(pick)) / sum(mns),
                                            err_train=res[(scheme, rho, b)][0], err_test=res[(scheme, rho, b)][1],
                                            layers=[dict(layer=layers_meta[i][0], r=curves_by_layer[i][rho][j][0],
                                                         k=curves_by_layer[i][rho][j][1])
                                                    for i, j in enumerate(pick)])) + "\n")
    # per-layer rho oracle (S0b-like, optimistic): any rho per layer, uniform per-layer budget
    oracle = {}
    for b in BUDGETS:
        tr = te = 0.0
        for cb, mn in zip(curves_by_layer, mns):
            pts = [p for rho in RHOS for p in cb[rho] if p[2] <= b * mn * (1 + 1e-6)]
            p = min(pts, key=lambda x: x[3])
            tr += p[3]
            te += p[4]
        oracle[b] = (tr / len(mns), te / len(mns))

    def table(scheme, col):
        rows = ["| rho | " + " | ".join("b=%.2f" % b for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
        for rho in RHOS:
            cells = ["%.4f" % res[(scheme, rho, b)][col] if (scheme, rho, b) in res else "-" for b in BUDGETS]
            rows.append("| %s%s | " % (rho, " (DataSVD)" if rho == 1.0 else "") + " | ".join(cells) + " |")
        return rows

    lines = ["# S0c summary (%s): one residual width, rank allocated per layer" % model_name, "",
             "Mean relative error over %d layers (lower is better). rho = kept fraction of the residual" % len(mns),
             "width in the shared pooled-PCA basis, the same for every layer. rho = 1.0 is DataSVD.", "",
             "## Global allocation (sum of train errors minimised at the total budget), HELD-OUT error", ""]
    lines += table("global", 1)
    lines += ["", "## Global allocation, TRAIN error", ""] + table("global", 0)
    lines += ["", "## Uniform allocation (every layer at budget x m n), HELD-OUT error", ""] + table("uniform", 1)
    lines += ["", "## Per-layer rho oracle (any rho per layer, uniform budget; NOT realisable, S0b-like)", "",
              "| | " + " | ".join("b=%.2f" % b for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS),
              "| test | " + " | ".join("%.4f" % oracle[b][1] for b in BUDGETS) + " |",
              "| train | " + " | ".join("%.4f" % oracle[b][0] for b in BUDGETS) + " |"]

    gate = []
    lines += ["", "## Gate: best rho < 1 (chosen on TRAIN) vs rho = 1.0, global allocation", "",
              "| budget | DataSVD test | best rho | its test | relative gain | >= %d%% |" % round(GATE_GAIN * 100),
              "|---|---|---|---|---|---|"]
    best_rho = {}
    for b in BUDGETS:
        if ("global", 1.0, b) not in res:
            continue
        ref = res[("global", 1.0, b)][1]
        cands = [(res[("global", r, b)][0], r) for r in RHOS if r < 1.0 and ("global", r, b) in res]
        if not cands:
            continue
        _, rb = min(cands)
        best_rho[b] = rb
        te = res[("global", rb, b)][1]
        gain = (ref - te) / ref
        ok = gain >= GATE_GAIN
        if b in GATE_BUDGETS:
            gate.append(ok)
        lines.append("| %.2f | %.4f | %s | %.4f | %+.1f%% | %s |" % (b, ref, rb, te, 100 * gain, "yes" if ok else "no"))
    passed = bool(gate) and all(gate) and len(gate) == len(GATE_BUDGETS)
    lines += ["", "Gate (all of budgets %s): **%s**" % (", ".join("%.2f" % b for b in GATE_BUDGETS),
                                                       "PASS" if passed else "FAIL"), ""]

    # per layer type, global allocation, at the best rho per budget
    types = sorted({t for _, t, _, _ in layers_meta})
    lines += ["## Per layer type, global allocation: DataSVD test / best-rho test", "",
              "| type | " + " | ".join("b=%.2f" % b for b in BUDGETS if b in best_rho) + " |",
              "|---|" + "---|" * len(best_rho)]
    for typ in types:
        idx = [i for i, (_, t, _, _) in enumerate(layers_meta) if t == typ]
        cells = []
        for b in BUDGETS:
            if b not in best_rho:
                continue
            vals = []
            for rho in (1.0, best_rho[b]):
                pick = res[("global", rho, b)][2]
                vals.append(sum(curves_by_layer[i][rho][pick[i]][4] for i in idx) / len(idx))
            cells.append("%.4f / %.4f" % tuple(vals))
        lines.append("| %s | " % typ + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return passed, res


# ----------------------------------------------------------------------------- selftest
def selftest():
    torch.manual_seed(0)
    d, h = 24, 40
    q, _ = torch.linalg.qr(torch.randn(d, d))
    spec = torch.tensor([10.0 * 0.7 ** i for i in range(d)])

    def sample(nn):
        return (torch.randn(nn, d) * spec.sqrt()) @ q.T

    cov = lambda x: x.T @ x / x.shape[0]
    x_tr, x_te = sample(6000), sample(6000)
    proj = torch.randn(d, h)
    z_tr, z_te = x_tr @ proj + 0.1 * torch.randn(6000, h), x_te @ proj + 0.1 * torch.randn(6000, h)
    layers = []
    for i in range(3):
        layers.append(("b.%d.reader" % i, "reader", torch.randn(h, d), cov(x_tr), cov(x_te)))
        layers.append(("b.%d.writer" % i, "writer", torch.randn(d, h), cov(z_tr), cov(z_te)))
    shared, _, _ = pooled_rotations([(r, w, s) for _, r, w, s, _ in layers])
    stream, _ = pooled_rotation_streaming([(r, w, s) for _, r, w, s, _ in layers], torch.device("cpu"))
    assert torch.allclose((stream @ shared.T).abs(), torch.eye(d), atol=1e-3), "streaming rotation differs"
    meta, curves = [], []
    for name, role, w, s_tr, s_te in layers:
        c = layer_curves(w, s_tr, s_te, role, shared, RHOS)
        mn = w.shape[0] * w.shape[1]
        # rho = 1 equals DataSVD in the original basis
        assert datasvd_check(w, s_tr, c[1.0], mn) < 2e-3, (name, datasvd_check(w, s_tr, c[1.0], mn))
        for rho, pts in c.items():
            costs = [p[2] for p in pts]
            assert costs == sorted(costs) and max(costs) <= mn, (name, rho, costs)
            etr = [p[3] for p in pts]
            assert all(etr[j + 1] <= etr[j] + 1e-4 for j in range(len(etr) - 1)), (name, rho, etr)
        assert c[1.0][-1][3] < 1e-4, (name, c[1.0][-1])          # full rank, full width = exact
        meta.append((name, role, w.shape[0], w.shape[1]))
        curves.append(c)
    mns = [m * n for _, _, m, n in meta]
    for rho in (0.5, 1.0):
        cur = [[(p[2], p[3], p[4]) for p in cb[rho]] for cb in curves]
        for b in (0.1, 0.3, 0.5):
            u, g = alloc_uniform(cur, mns, b), alloc_global(cur, mns, b)
            assert g is not None
            assert sum(cur[i][j][0] for i, j in enumerate(g)) <= b * sum(mns) * (1 + 1e-6)
            if u is not None:
                assert mean_err(cur, g, 1) <= mean_err(cur, u, 1) + 1e-9
    os.makedirs("outputs/s0c_selftest", exist_ok=True)
    passed, _ = analyse(meta, curves, "outputs/s0c_selftest", "selftest")
    print("selftest OK (gate on synthetic data: %s)" % passed)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out", default="outputs/s0c")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--n-seq-test", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--min-dim", type=int, default=64)
    ap.add_argument("--max-layers", type=int, default=0, help="smoke tests only")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False      # errors near 1e-3 must not be TF32 noise
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    ids_tr = split_ids(tok, "train", args.n_seq, args.seq_len)
    ids_te = split_ids(tok, "validation", args.n_seq_test, args.seq_len)
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    print("calibration (fit)", tuple(ids_tr.shape), "held-out", tuple(ids_te.shape))
    model.to(dev).eval()
    layers = [(n, m) for n, m in target_layers(model, args.min_dim)
              if layer_meta(n)[0] % args.layer_stride == 0 and role_of(n)]
    if args.max_layers:
        layers = layers[: args.max_layers]
    t0 = time.time()
    g_tr = {k: v.cpu() for k, v in collect_grams(model, layers, ids_tr, args.batch, dev).items()}
    g_te = {k: v.cpu() for k, v in collect_grams(model, layers, ids_te, args.batch, dev).items()}
    weights = {n: weight_of(m).clone().cpu() for n, m in layers}
    model.to("cpu")
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print("%d layers, grams collected in %.0f s" % (len(layers), time.time() - t0), flush=True)

    shared, d = pooled_rotation_streaming(((role_of(n), weights[n], g_tr[n]) for n, _ in layers), dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print("residual width d = %d; pooled rotation ready" % d, flush=True)

    meta, curves, worst = [], [], 0.0
    with open(os.path.join(args.out, "curves.jsonl"), "w") as f:
        for i, (name, _) in enumerate(layers):
            t1 = time.time()
            w, s_tr, s_te = weights.pop(name).to(dev), g_tr.pop(name).to(dev), g_te.pop(name).to(dev)
            role = role_of(name)
            depth, typ = layer_meta(name)
            c = layer_curves(w, s_tr, s_te, role, shared, RHOS)
            if i % 7 == 0:
                worst = max(worst, datasvd_check(w, s_tr, c[1.0], w.shape[0] * w.shape[1]))
            for rho, pts in c.items():
                for r, k, cost, etr, ete in pts:
                    f.write(json.dumps(dict(layer=name, type=typ, depth=depth, role=role, m=w.shape[0], n=w.shape[1],
                                            rho=rho, k=k, r=r, cost=cost, cost_frac=cost / (w.shape[0] * w.shape[1]),
                                            err_train=etr, err_test=ete)) + "\n")
            f.flush()
            meta.append((name, typ, w.shape[0], w.shape[1]))
            curves.append(c)
            print("[%d/%d] %s %dx%d %s  %.0f s" % (i + 1, len(layers), name, w.shape[0], w.shape[1], role,
                                                  time.time() - t1), flush=True)
    print("rho = 1 vs independent DataSVD: max |diff| of relative train error = %.2e" % worst, flush=True)
    passed, _ = analyse(meta, curves, args.out, args.model)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(vars(args), budgets=BUDGETS, rhos=RHOS, cost_grid=CF, gate_budgets=GATE_BUDGETS,
                       gate_gain=GATE_GAIN, d=d, n_layers=len(layers), datasvd_check=worst,
                       seconds=time.time() - t0), f, indent=1)
    print("done in %.0f s; gate %s; see %s/summary.md" % (time.time() - t0, "PASS" if passed else "FAIL", args.out))


if __name__ == "__main__":
    main()
