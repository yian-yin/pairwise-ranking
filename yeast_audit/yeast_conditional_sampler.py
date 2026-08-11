#!/usr/bin/env python3
"""Correct fixed-budget sampling from cross-fitted retention probabilities.

The earlier combined audit used predicted probabilities directly as PPS weights. For
rare edges that is close to correct, but it under-selects edges with large predicted
probability. Here we test (i) independent Bernoulli draws with a minimal exact-budget
adjustment and (ii) fixed-size sampling from inclusion odds p/(1-p), the natural
weights after conditioning independent Bernoulli selection on sample size.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import yeast_combined_sampler as comb
import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_conditional"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260816)


def fit_predictions(X, y, model_kind):
    p = np.zeros(len(y), float)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260816)
    for k, (tr, te) in enumerate(folds.split(X, y), 1):
        if model_kind == "logistic":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, solver="lbfgs"))
        else:
            model = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=.07, max_leaf_nodes=15,
                min_samples_leaf=50, l2_regularization=1.0,
                random_state=20260816 + k,
            )
        model.fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])[:, 1]
    return np.clip(p, 1e-9, 1 - 1e-9)


def fixed_pps(items, weights, budget):
    w = np.asarray(weights, float)
    w[~np.isfinite(w)] = 0.0
    w = np.maximum(w, 0.0)
    if np.count_nonzero(w) < budget:
        w += 1e-15
    ids = RNG.choice(len(items), size=budget, replace=False, p=w / w.sum())
    return ids, {items[int(i)] for i in ids}


def bernoulli_adjusted(items, p, budget):
    keep = RNG.random(len(p)) < p
    idx = np.flatnonzero(keep)
    if len(idx) > budget:
        # Conditional on having too many draws, remove primarily low-probability inclusions.
        remove = len(idx) - budget
        q = np.clip((1 - p[idx]) / p[idx], 1e-12, None)
        drop = RNG.choice(idx, size=remove, replace=False, p=q / q.sum())
        keep[drop] = False
    elif len(idx) < budget:
        add = budget - len(idx)
        excluded = np.flatnonzero(~keep)
        q = np.clip(p[excluded] / (1 - p[excluded]), 1e-12, None)
        chosen = RNG.choice(excluded, size=add, replace=False, p=q / q.sum())
        keep[chosen] = True
    ids = np.flatnonzero(keep)
    return ids, {items[int(i)] for i in ids}


def evaluate(items, selector, budget, features, reps=6):
    excess, raw, nulls, rhos, ns, comp = [], [], [], [], [], []
    for rep in range(reps):
        ids, g = selector()
        z = core.graph_with_null(g, null_reps=1)
        excess.append(z["excess"]); raw.append(z["observed"]["negative"])
        nulls.extend(z["null_negative"]); rhos.append(z["observed"]["rho"]); ns.append(z["observed"]["n"])
        comp.append({name: float(x[ids].mean()) for name, x in features.items()})
        print(rep + 1, excess[-1], ns[-1], flush=True)
    return {
        "excess": core.summarize(excess), "raw_negative": raw,
        "null_negative": nulls, "rho": core.summarize(rhos),
        "nodes": core.summarize(ns), "composition": comp,
    }


def main():
    C = core.parse_costanzo()
    lt_neg, lt_pos, pair_pmids, gid_to_orfs = comb.parse_biogrid_attention()
    pmids, g2p_rows = comb.parse_gene2pubmed(gid_to_orfs)
    truth = C["neg"] | C["pos"]
    items = sorted(truth)
    literature = truth & (lt_neg | lt_pos)
    budget = len(literature)
    actual_nodes = core.nodes(literature)
    y = np.asarray([e in literature for e in items], np.int8)
    selected = y.astype(bool)

    P = comb.prof.aggregate_profiles(items)
    deg = comb.truth_degrees(items)
    logpop = np.empty(len(items)); logco = np.empty(len(items)); logdeg = np.empty(len(items))
    signpos = np.empty(len(items)); dual = np.empty(len(items)); in_support = np.empty(len(items), bool)
    for i, e in enumerate(items):
        a, b = e; pa = pmids.get(a, set()); pb = pmids.get(b, set())
        logpop[i] = np.log1p((1 + len(pa)) * (1 + len(pb)))
        logco[i] = np.log1p(len((pa & pb) - pair_pmids.get(e, set())))
        logdeg[i] = np.log1p(deg[a] * deg[b])
        signpos[i] = float(e in C["pos"]); dual[i] = float(e in C["dual"])
        in_support[i] = a in actual_nodes and b in actual_nodes
        if (i + 1) % 200000 == 0:
            print("features", i + 1, flush=True)

    names = ["logpop", "logco", "max_positive", "max_absolute", "mean_corr", "log_truth_degree_product", "positive_sign", "dual_sign"]
    arrays = {
        "logpop": logpop, "logco": logco,
        "max_positive": P["max_positive"].astype(float),
        "max_absolute": P["max_absolute"].astype(float),
        "mean_corr": P["mean_corr"].astype(float),
        "log_truth_degree_product": logdeg,
        "positive_sign": signpos, "dual_sign": dual,
    }
    X = np.column_stack([arrays[n] for n in names])

    result = {
        "definition": {
            "truth": "Costanzo significant union, P<0.05 and |epsilon|>=0.08",
            "literature": "inclusive BioGRID Low Throughput intersect truth",
            "conditional_weights": "odds p/(1-p) from 3-fold out-of-fold retention predictions",
            "bernoulli_adjustment": "minimal adjustment to exact retained-edge budget",
        },
        "counts": {
            "truth_edges": len(items), "budget": budget,
            "actual_nodes": len(actual_nodes), "support_truth_edges": int(in_support.sum()),
            "gene2pubmed_rows": g2p_rows,
        },
        "actual": {
            "graph": core.graph_with_null(literature, null_reps=5),
            "composition": {n: float(x[selected].mean()) for n, x in arrays.items()},
        },
        "models": {},
    }

    for kind in ("logistic", "hgb"):
        print("fitting", kind, flush=True)
        p = fit_predictions(X, y, kind)
        odds = p / (1 - p)
        model = {
            "auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "probability": comb.describe(p),
            "samplers": {},
        }
        model["samplers"]["bernoulli_adjusted"] = evaluate(
            items, lambda p=p: bernoulli_adjusted(items, p, budget), budget, arrays, reps=8
        )
        for temp in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            w = np.power(odds, temp)
            model["samplers"][f"odds_temp_{temp}"] = evaluate(
                items, lambda w=w: fixed_pps(items, w, budget), budget, arrays, reps=6
            )
        # Condition on the actual selected node support, then apply the same OOF odds.
        support_items = [items[i] for i in np.flatnonzero(in_support)]
        support_odds = odds[in_support]
        support_features = {n: x[in_support] for n, x in arrays.items()}
        model["support_restricted"] = evaluate(
            support_items,
            lambda si=support_items, sw=support_odds: fixed_pps(si, sw, budget),
            budget, support_features, reps=8,
        )
        result["models"][kind] = model

    (OUT / "conditional_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (OUT / "conditional_summary.tsv").open("w") as f:
        f.write("model\tsampler\tmedian_excess\trange\tmedian_nodes\n")
        a = result["actual"]
        f.write(f"actual\tactual\t{a['graph']['excess']}\t{a['graph']['excess']}\t{result['counts']['actual_nodes']}\n")
        for kind, model in result["models"].items():
            for name, z in model["samplers"].items():
                e = z["excess"]
                f.write(f"{kind}\t{name}\t{e['median']}\t{e['min']}-{e['max']}\t{z['nodes']['median']}\n")
            z = model["support_restricted"]; e = z["excess"]
            f.write(f"{kind}\tsupport_restricted_odds\t{e['median']}\t{e['min']}-{e['max']}\t{z['nodes']['median']}\n")
    print((OUT / "conditional_summary.tsv").read_text(), flush=True)


if __name__ == "__main__":
    main()
