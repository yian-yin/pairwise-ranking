#!/usr/bin/env python3
"""Independent Costanzo profile-similarity sampler audit.

Aggregates the official allele-level cc_ALL matrix to gene-pair covariates for
all significant Costanzo edges, then tests profile-weighted and profile-module
sampling against actual literature selection at the same retained-edge budget.
"""
from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results_profile"
OUT.mkdir(parents=True, exist_ok=True)
PROFILE = DATA / "costanzo_profile.zip"
RNG = np.random.default_rng(20260813)


def aggregate_profiles(items):
    edge_index = {e: i for i, e in enumerate(items)}
    max_positive = np.zeros(len(items), dtype=np.float32)
    max_absolute = np.zeros(len(items), dtype=np.float32)
    mean_sum = np.zeros(len(items), dtype=np.float64)
    mean_count = np.zeros(len(items), dtype=np.int32)

    with zipfile.ZipFile(PROFILE) as z:
        name = next(n for n in z.namelist() if n.endswith("cc_ALL.txt"))
        with z.open(name) as f:
            allele_header = f.readline().decode(errors="replace").rstrip("\r\n").split("\t")[2:]
            orf_header = [core.orf(x) for x in f.readline().decode(errors="replace").rstrip("\r\n").split("\t")[2:]]
            cols_by_orf = defaultdict(list)
            for j, g in enumerate(orf_header):
                if g:
                    cols_by_orf[g].append(j)

            wanted = defaultdict(list)
            for idx, (a, b) in enumerate(items):
                for j in cols_by_orf.get(b, ()):
                    wanted[a].append((j, idx))
                for j in cols_by_orf.get(a, ()):
                    wanted[b].append((j, idx))

            nrows = 0
            for raw in f:
                c = raw.decode(errors="replace").rstrip("\r\n").split("\t")
                if len(c) < 3:
                    continue
                g = core.orf(c[1])
                if not g or g not in wanted:
                    continue
                values = c[2:]
                for j, idx in wanted[g]:
                    if j >= len(values):
                        continue
                    s = values[j]
                    if not s or s == "NaN":
                        continue
                    try:
                        v = float(s)
                    except ValueError:
                        continue
                    if v > max_positive[idx]:
                        max_positive[idx] = v
                    av = abs(v)
                    if av > max_absolute[idx]:
                        max_absolute[idx] = av
                    mean_sum[idx] += v
                    mean_count[idx] += 1
                nrows += 1
                if nrows % 500 == 0:
                    print("profile rows", nrows, flush=True)

    mean_corr = np.divide(mean_sum, mean_count, out=np.zeros_like(mean_sum), where=mean_count > 0).astype(np.float32)
    return {
        "max_positive": max_positive,
        "max_absolute": max_absolute,
        "mean_corr": mean_corr,
        "observations": mean_count,
    }


def weighted_sample(items, weights, budget):
    w = np.asarray(weights, float)
    w[~np.isfinite(w)] = 0.0
    w = np.maximum(w, 0.0)
    if np.count_nonzero(w) < budget:
        w = w + 1e-8
    p = w / w.sum()
    ids = RNG.choice(len(items), size=budget, replace=False, p=p)
    return {items[int(i)] for i in ids}


def evaluate(items, weights, budget, reps=5):
    ex, raw, null, rho = [], [], [], []
    for rep in range(reps):
        g = weighted_sample(items, weights, budget)
        z = core.graph_with_null(g, null_reps=1)
        ex.append(z["excess"]); raw.append(z["observed"]["negative"])
        null.extend(z["null_negative"]); rho.append(z["observed"]["rho"])
        print("rep", rep+1, "excess", ex[-1], flush=True)
    return {"excess": core.summarize(ex), "raw_negative": raw, "null_negative": null, "rho": core.summarize(rho)}


def build_modules(items, sim, threshold, resolution=1.0):
    G = nx.Graph()
    for (a, b), w in zip(items, sim):
        if w >= threshold:
            G.add_edge(a, b, weight=float(w))
    # Include all genes even if isolated so their module IDs remain explicit.
    G.add_nodes_from(core.nodes(set(items)))
    communities = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=20260813)
    module = {}
    for k, C in enumerate(communities):
        for g in C:
            module[g] = k
    same = np.asarray([1.0 if module[a] == module[b] else 0.0 for a, b in items], dtype=float)
    sizes = sorted((len(C) for C in communities), reverse=True)
    return same, {"n_modules": len(communities), "largest_sizes": sizes[:20], "threshold": threshold, "resolution": resolution, "graph_edges": G.number_of_edges()}


def main():
    C = core.parse_costanzo()
    B = core.parse_biogrid()
    truth = C["neg"] | C["pos"]
    literature = truth & (B["ln"] | B["lp"])
    items = sorted(truth)
    budget = len(literature)
    selected = np.asarray([e in literature for e in items], dtype=bool)

    P = aggregate_profiles(items)
    result = {
        "definition": {
            "truth": "Costanzo significant union, P<0.05 and |epsilon|>=0.08",
            "literature": "inclusive BioGRID Low Throughput intersected with truth",
            "profile_source": "official cc_ALL allele-level profile-correlation matrix",
            "gene_pair_aggregation": "max positive, max absolute, and mean across available allele-pair correlations",
        },
        "counts": {
            "truth_edges": len(truth), "truth_nodes": len(core.nodes(truth)),
            "literature_edges": budget, "literature_nodes": len(core.nodes(literature)),
            "profile_covered_edges": int(np.sum(P["observations"] > 0)),
            "profile_coverage_fraction": float(np.mean(P["observations"] > 0)),
        },
        "covariate_means": {
            "selected_max_positive": float(P["max_positive"][selected].mean()),
            "unselected_max_positive": float(P["max_positive"][~selected].mean()),
            "selected_max_absolute": float(P["max_absolute"][selected].mean()),
            "unselected_max_absolute": float(P["max_absolute"][~selected].mean()),
            "selected_mean_corr": float(P["mean_corr"][selected].mean()),
            "unselected_mean_corr": float(P["mean_corr"][~selected].mean()),
        },
        "actual": core.graph_with_null(literature, null_reps=5),
        "samplers": {},
    }

    specs = {}
    for gamma in (0.5, 1.0, 2.0, 4.0):
        specs[f"max_positive_g{gamma}"] = np.power(P["max_positive"] + 1e-5, gamma)
        specs[f"max_absolute_g{gamma}"] = np.power(P["max_absolute"] + 1e-5, gamma)
    for gamma in (1.0, 2.0, 4.0):
        specs[f"shifted_mean_g{gamma}"] = np.power(np.clip((P["mean_corr"] + 1.0) / 2.0, 1e-5, None), gamma)

    for name, w in specs.items():
        print("sampler", name, flush=True)
        result["samplers"][name] = evaluate(items, w, budget, reps=5)

    result["modules"] = {}
    for threshold in (0.15, 0.20, 0.25, 0.30):
        same, meta = build_modules(items, P["max_positive"], threshold=threshold)
        entry = {"meta": meta, "samplers": {}}
        for boost in (2.0, 5.0, 20.0, 100.0):
            w = 1.0 + boost * same
            entry["samplers"][f"boost_{boost}"] = evaluate(items, w, budget, reps=4)
        result["modules"][f"threshold_{threshold}"] = entry

    result["deterministic_top_k"] = {}
    for name, w in {
        "max_positive": P["max_positive"],
        "max_absolute": P["max_absolute"],
        "mean_corr": P["mean_corr"],
    }.items():
        ids = np.argpartition(w, -budget)[-budget:]
        g = {items[int(i)] for i in ids}
        result["deterministic_top_k"][name] = core.graph_with_null(g, null_reps=3)

    (OUT / "profile_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [("actual", "literature", result["actual"]["excess"], str(result["actual"]["excess"]))]
    for name, z in result["samplers"].items():
        e = z["excess"]; lines.append(("profile", name, e["median"], f"{e['min']}-{e['max']}"))
    for threshold, entry in result["modules"].items():
        for name, z in entry["samplers"].items():
            e = z["excess"]; lines.append((threshold, name, e["median"], f"{e['min']}-{e['max']}"))
    for name, z in result["deterministic_top_k"].items():
        lines.append(("top_k", name, z["excess"], str(z["excess"])))
    with (OUT / "profile_summary.tsv").open("w") as f:
        f.write("family\tspec\tmedian_excess\trange\n")
        for x in lines:
            f.write("\t".join(map(str, x)) + "\n")
    print((OUT / "profile_summary.tsv").read_text(), flush=True)


if __name__ == "__main__":
    main()
