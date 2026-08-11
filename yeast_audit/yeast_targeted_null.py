#!/usr/bin/env python3
"""Targeted independent audit with inclusive throughput and degree-preserving nulls.

The BioGRID convention here treats a hybrid `High Throughput|Low Throughput`
record as belonging to both observation processes. This is reported alongside the
strict exact-throughput construction in the earlier audit.
"""
from __future__ import annotations

import json, math, re, time, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results_targeted"
OUT.mkdir(parents=True, exist_ok=True)
BIOGRID = DATA / "biogrid.zip"
COSTANZO = DATA / "costanzo.zip"
RNG = np.random.default_rng(20260811)
TAX = {"559292", "4932"}
NEG = {
    "Negative Genetic", "Synthetic Growth Defect", "Synthetic Lethality",
    "Dosage Growth Defect", "Dosage Lethality", "Phenotypic Enhancement",
    "Synthetic Haploinsufficiency",
}
POS = {"Positive Genetic", "Synthetic Rescue", "Dosage Rescue", "Phenotypic Suppression"}
RX = re.compile(r"Y[A-P][LR]\d{3}[WC](?:-[A-Z])?", re.I)


def orf(s):
    m = RX.search((s or "").upper())
    return m.group(0) if m else None


def edge(a, b):
    a, b = orf(a), orf(b)
    if not a or not b or a == b:
        return None
    return (a, b) if a < b else (b, a)


def nodes(E):
    return {v for e in E for v in e}


def induce(E, V):
    return {e for e in E if e[0] in V and e[1] in V}


def parse_costanzo():
    neg, pos = set(), set()
    with zipfile.ZipFile(COSTANZO) as z:
        for name in [n for n in z.namelist() if n.endswith(".txt") and "/SGA_" in n]:
            with z.open(name) as f:
                h = f.readline().decode(errors="replace").rstrip().split("\t")
                ix = {x: i for i, x in enumerate(h)}
                q, a, ei, pi = [ix[x] for x in ["Query Strain ID", "Array Strain ID", "Genetic interaction score (ε)", "P-value"]]
                for raw in f:
                    c = raw.decode(errors="replace").rstrip().split("\t")
                    if len(c) <= max(q, a, ei, pi):
                        continue
                    e = edge(c[q], c[a])
                    if e is None:
                        continue
                    try:
                        eps, pv = float(c[ei]), float(c[pi])
                    except ValueError:
                        continue
                    if pv < 0.05 and eps <= -0.08:
                        neg.add(e)
                    elif pv < 0.05 and eps >= 0.08:
                        pos.add(e)
            print("parsed", name, flush=True)
    dual = neg & pos
    return {"neg": neg, "pos": pos, "negx": neg - dual, "posx": pos - dual, "dual": dual}


def parse_biogrid():
    # inclusive sets: hybrid records belong to both throughput categories
    out = {k: set() for k in ["ln", "lp", "hn", "hp", "ln_exact", "lp_exact", "hn_exact", "hp_exact"]}
    with zipfile.ZipFile(BIOGRID) as z:
        name = next(n for n in z.namelist() if n.endswith(".tab3.txt"))
        with z.open(name) as f:
            h = f.readline().decode(errors="replace").rstrip().split("\t")
            ix = {x: i for i, x in enumerate(h)}
            names = ["Systematic Name Interactor A", "Systematic Name Interactor B", "Experimental System", "Experimental System Type", "Throughput", "Organism ID Interactor A", "Organism ID Interactor B"]
            I = {x: ix[x] for x in names}; M = max(I.values())
            for raw in f:
                c = raw.decode(errors="replace").rstrip().split("\t")
                if len(c) <= M:
                    continue
                if c[I[names[5]]] not in TAX or c[I[names[6]]] not in TAX:
                    continue
                if c[I[names[3]]].lower() != "genetic":
                    continue
                e = edge(c[I[names[0]]], c[I[names[1]]])
                if e is None:
                    continue
                system, throughput = c[I[names[2]]], c[I[names[4]]]
                sign = "n" if system in NEG else "p" if system in POS else None
                if sign is None:
                    continue
                if "Low Throughput" in throughput:
                    out["l" + sign].add(e)
                if "High Throughput" in throughput:
                    out["h" + sign].add(e)
                if throughput == "Low Throughput":
                    out["l" + sign + "_exact"].add(e)
                if throughput == "High Throughput":
                    out["h" + sign + "_exact"].add(e)
    return out


def bh(E):
    E = sorted(E); V = sorted(nodes(set(E))); n, m = len(V), len(E)
    if m == 0:
        return {"negative": 0, "rho": float("nan"), "n": n, "m": m}
    ix = {v: i for i, v in enumerate(V)}
    uv = np.asarray([(ix[a], ix[b]) for a, b in E], dtype=np.int64)
    row = np.r_[uv[:, 0], uv[:, 1]]; col = np.r_[uv[:, 1], uv[:, 0]]
    A = sparse.csr_matrix((np.ones(2*m), (row, col)), shape=(n, n))
    d = np.asarray(A.sum(axis=1)).ravel()
    rho = float((d @ d) / d.sum() - 1.0)
    r = math.sqrt(max(rho, 1e-12))
    H = sparse.diags((r*r - 1.0) + d) - r*A
    if n <= 700:
        vals = np.linalg.eigvalsh(H.toarray())
    else:
        k = min(96, n-2)
        vals = np.sort(eigsh(H, k=k, which="SA", return_eigenvectors=False, tol=1e-6, maxiter=300000))
        if vals[-1] < -1e-7:
            raise RuntimeError("96 eigenvalues insufficient")
    return {"negative": int(np.sum(vals < -1e-7)), "rho": rho, "n": n, "m": m}


def rewire(E, attempts_per_edge=10):
    L = list(sorted(E)); S = set(L); m = len(L); success = 0
    for _ in range(attempts_per_edge*m):
        i, j = RNG.integers(0, m, size=2)
        if i == j:
            continue
        a, b = L[int(i)]; c, d = L[int(j)]
        if len({a,b,c,d}) < 4:
            continue
        if RNG.random() < .5:
            x, y = tuple(sorted((a,d))), tuple(sorted((c,b)))
        else:
            x, y = tuple(sorted((a,c))), tuple(sorted((b,d)))
        if x[0] == x[1] or y[0] == y[1] or x == y or x in S or y in S:
            continue
        oldx, oldy = L[int(i)], L[int(j)]
        S.remove(oldx); S.remove(oldy); S.add(x); S.add(y)
        L[int(i)], L[int(j)] = x, y
        success += 1
    return S, success


def graph_with_null(E, null_reps=3):
    observed = bh(E)
    null = []; success = []
    for _ in range(null_reps):
        R, s = rewire(E)
        null.append(bh(R)["negative"]); success.append(s)
    med = float(np.median(null))
    return {"observed": observed, "null_negative": null, "swap_success": success, "excess": float(observed["negative"] - med)}


def sample(E, m):
    L = sorted(E)
    return {L[int(i)] for i in RNG.choice(len(L), m, replace=False)}


def summarize(vals):
    a = np.asarray(vals, float)
    return {"values": list(map(float, a)), "median": float(np.median(a)), "mean": float(np.mean(a)), "min": float(np.min(a)), "max": float(np.max(a))}


def matched(label, G, subsample_reps=5, null_reps=2):
    V = set.intersection(*[nodes(E) for E in G.values()])
    H = {k: induce(E, V) for k, E in G.items()}
    budget = min(map(len, H.values()))
    ans = {"label": label, "nodes": len(V), "budget": budget, "sizes": {k: len(E) for k,E in H.items()}, "graphs": {}}
    for name, E in H.items():
        ex, raw, nulls, rhos = [], [], [], []
        nrep = 1 if len(E) == budget else subsample_reps
        for _ in range(nrep):
            Q = E if len(E) == budget else sample(E, budget)
            z = graph_with_null(Q, null_reps=null_reps)
            ex.append(z["excess"]); raw.append(z["observed"]["negative"]); nulls.extend(z["null_negative"]); rhos.append(z["observed"]["rho"])
        ans["graphs"][name] = {"excess": summarize(ex), "raw_negative": raw, "null_negative": nulls, "rho": summarize(rhos)}
    return ans


def same_truth(truth, selected, uniform_reps=20, null_reps=3):
    actual = graph_with_null(selected, null_reps=null_reps)
    ux, uraw, unull, urho = [], [], [], []
    for i in range(uniform_reps):
        Q = sample(truth, len(selected))
        z = graph_with_null(Q, null_reps=1)
        ux.append(z["excess"]); uraw.append(z["observed"]["negative"]); unull.extend(z["null_negative"]); urho.append(z["observed"]["rho"])
        print("uniform", i+1, "/", uniform_reps, ux[-1], flush=True)
    return {
        "truth_edges": len(truth), "truth_nodes": len(nodes(truth)), "budget": len(selected), "selected_nodes": len(nodes(selected)),
        "actual": actual,
        "uniform": {"excess": summarize(ux), "raw_negative": uraw, "null_negative": unull, "rho": summarize(urho)},
    }


def main():
    C = parse_costanzo(); B = parse_biogrid()
    ln, lp, hn, hp = B["ln"], B["lp"], B["hn"], B["hp"]
    ld, hd = ln & lp, hn & hp
    result = {
        "definitions": {"throughput": "inclusive: hybrid records in both LT and HT", "costanzo": "P<0.05 and |epsilon|>=0.08", "null": "10m attempted degree-preserving swaps; median null count"},
        "source": {k: len(v) for k,v in B.items()},
        "dual": {"LT": len(ld), "HT": len(hd), "Costanzo": len(C["dual"])},
    }
    result["matched_pooled_inclusive"] = matched("pooled inclusive", {"LT": ln|lp, "HTneg": hn, "HTpos": hp}, 5, 2)
    result["matched_neg_exclusive_inclusive"] = matched("negative exclusive inclusive", {"LTneg": ln-ld, "HTneg": hn-hd}, 5, 2)
    result["matched_pos_exclusive_inclusive"] = matched("positive exclusive inclusive", {"LTpos": lp-ld, "HTpos": hp-hd}, 5, 2)
    T = C["neg"] | C["pos"]; S = T & (ln|lp)
    result["same_truth_inclusive_full"] = same_truth(T, S, 20, 5)
    result["same_truth_inclusive_support"] = same_truth(induce(T, nodes(S)), S, 20, 3)
    (OUT/"targeted_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = []
    for key, val in result.items():
        if key.startswith("matched_"):
            for g, z in val["graphs"].items():
                lines.append((key,g,val["nodes"],val["budget"],z["excess"]["median"],f"{z['excess']['min']}-{z['excess']['max']}",z["raw_negative"],z["null_negative"]))
        elif key.startswith("same_truth_"):
            a=val["actual"]; u=val["uniform"]
            lines.append((key,"actual",val["truth_nodes"],val["budget"],a["excess"],str(a["excess"]),[a["observed"]["negative"]],a["null_negative"]))
            lines.append((key,"uniform",val["truth_nodes"],val["budget"],u["excess"]["median"],f"{u['excess']['min']}-{u['excess']['max']}",u["raw_negative"],u["null_negative"]))
    with (OUT/"targeted_summary.tsv").open("w") as f:
        f.write("analysis\tgraph\tnodes\tbudget\tmedian_excess\trange\traw_negative\tnull_negative\n")
        for x in lines: f.write("\t".join(map(str,x))+"\n")
    print((OUT/"targeted_summary.tsv").read_text(), flush=True)

if __name__ == "__main__":
    main()
