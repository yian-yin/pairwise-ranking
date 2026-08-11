#!/usr/bin/env python3
"""Degree-preserving null constrained to the Costanzo truth edge set.

This asks whether the literature graph's structural yield follows merely from its
selected node degrees. Starting from the actual literature-selected true-edge graph,
we perform double-edge swaps that preserve every node degree and require every
proposed replacement edge to remain in the Costanzo significant-edge universe.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_truth_null"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260817)


def truth_constrained_swaps(start, truth, target_success, max_attempts):
    L = list(sorted(start)); S = set(L); m = len(L)
    success = 0; attempts = 0
    while success < target_success and attempts < max_attempts:
        attempts += 1
        i, j = RNG.integers(0, m, size=2)
        if i == j:
            continue
        i, j = int(i), int(j)
        a, b = L[i]; c, d = L[j]
        if len({a,b,c,d}) < 4:
            continue
        if RNG.random() < .5:
            x, y = tuple(sorted((a,d))), tuple(sorted((c,b)))
        else:
            x, y = tuple(sorted((a,c))), tuple(sorted((b,d)))
        if x[0] == x[1] or y[0] == y[1] or x == y:
            continue
        if x not in truth or y not in truth or x in S or y in S:
            continue
        oldx, oldy = L[i], L[j]
        S.remove(oldx); S.remove(oldy); S.add(x); S.add(y)
        L[i], L[j] = x, y
        success += 1
        if success % 10000 == 0:
            print("accepted", success, "attempts", attempts, flush=True)
    return S, {"success": success, "attempts": attempts, "acceptance": success / max(attempts,1)}


def edge_overlap(A,B):
    return len(A&B) / max(len(A),1)


def main():
    C = core.parse_costanzo(); B = core.parse_biogrid()
    truth = C["neg"] | C["pos"]
    actual = truth & (B["ln"] | B["lp"])
    actual_bh = core.graph_with_null(actual, null_reps=5)
    result = {
        "definition": {
            "truth": "Costanzo significant union, P<0.05 and |epsilon|>=0.08",
            "actual": "inclusive BioGRID Low Throughput intersect truth",
            "null": "double-edge swaps preserving exact degrees and requiring replacement edges in Costanzo truth",
        },
        "counts": {"truth_edges": len(truth), "actual_edges": len(actual), "actual_nodes": len(core.nodes(actual))},
        "actual": actual_bh,
        "replicates": [],
    }
    for rep in range(5):
        print("replicate", rep+1, flush=True)
        g, mixing = truth_constrained_swaps(
            actual, truth,
            target_success=5*len(actual),
            max_attempts=30_000_000,
        )
        z = core.graph_with_null(g, null_reps=2)
        result["replicates"].append({
            "mixing": mixing,
            "edge_overlap_with_actual": edge_overlap(g, actual),
            "graph": z,
        })
        print("result", z["excess"], "overlap", result["replicates"][-1]["edge_overlap_with_actual"], flush=True)
    (OUT/"truth_constrained_null.json").write_text(json.dumps(result,indent=2))
    with (OUT/"truth_constrained_summary.tsv").open("w") as f:
        f.write("replicate\texcess\traw_negative\tnull_negative\tsuccessful_swaps\tattempts\tacceptance\tedge_overlap\n")
        f.write(f"actual\t{actual_bh['excess']}\t{actual_bh['observed']['negative']}\t{actual_bh['null_negative']}\t\t\t\t1.0\n")
        for i,r in enumerate(result["replicates"],1):
            z=r["graph"]; m=r["mixing"]
            f.write(f"{i}\t{z['excess']}\t{z['observed']['negative']}\t{z['null_negative']}\t{m['success']}\t{m['attempts']}\t{m['acceptance']}\t{r['edge_overlap_with_actual']}\n")
    print((OUT/"truth_constrained_summary.tsv").read_text(),flush=True)

if __name__=='__main__': main()
