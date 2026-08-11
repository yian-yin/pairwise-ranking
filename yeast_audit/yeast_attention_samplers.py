#!/usr/bin/env python3
"""Independent attention-sampler audit on Costanzo truth.

Uses official BioGRID + Costanzo + NCBI gene2pubmed data. It asks whether any
static edgewise sampler based on node publication popularity and de-circularized
pair co-mention can reproduce the structural yield of actual literature selection.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results_attention"
OUT.mkdir(parents=True, exist_ok=True)
G2P = DATA / "gene2pubmed.gz"
RNG = np.random.default_rng(20260812)


def parse_biogrid_attention():
    """Return inclusive LT edges, pair-report PMIDs, and ORF<->Entrez map."""
    lt_neg, lt_pos = set(), set()
    pair_pmids = defaultdict(set)
    orf_gid_votes = defaultdict(Counter)
    with zipfile.ZipFile(core.BIOGRID) as z:
        name = next(n for n in z.namelist() if n.endswith(".tab3.txt"))
        with z.open(name) as f:
            h = f.readline().decode(errors="replace").rstrip().split("\t")
            ix = {x: i for i, x in enumerate(h)}
            req = [
                "Entrez Gene Interactor A", "Entrez Gene Interactor B",
                "Systematic Name Interactor A", "Systematic Name Interactor B",
                "Experimental System", "Experimental System Type", "Throughput",
                "Publication Source", "Organism ID Interactor A", "Organism ID Interactor B",
            ]
            I = {x: ix[x] for x in req}; M = max(I.values())
            for raw in f:
                c = raw.decode(errors="replace").rstrip().split("\t")
                if len(c) <= M:
                    continue
                if c[I[req[8]]] not in core.TAX or c[I[req[9]]] not in core.TAX:
                    continue
                oa, ob = core.orf(c[I[req[2]]]), core.orf(c[I[req[3]]])
                ga, gb = c[I[req[0]]].strip(), c[I[req[1]]].strip()
                if oa and ga.isdigit():
                    orf_gid_votes[oa][ga] += 1
                if ob and gb.isdigit():
                    orf_gid_votes[ob][gb] += 1
                if c[I[req[5]]].lower() != "genetic" or "Low Throughput" not in c[I[req[6]]]:
                    continue
                e = core.edge(c[I[req[2]]], c[I[req[3]]])
                if e is None:
                    continue
                system = c[I[req[4]]]
                if system in core.NEG:
                    lt_neg.add(e)
                elif system in core.POS:
                    lt_pos.add(e)
                else:
                    continue
                pub = c[I[req[7]]].strip()
                pmid = pub.split(":", 1)[1] if pub.startswith("PUBMED:") else pub
                if pmid:
                    pair_pmids[e].add(pmid)
    orf_to_gid = {orf: votes.most_common(1)[0][0] for orf, votes in orf_gid_votes.items() if votes}
    gid_to_orfs = defaultdict(set)
    for orf, gid in orf_to_gid.items():
        gid_to_orfs[gid].add(orf)
    return {
        "lt_neg": lt_neg, "lt_pos": lt_pos, "pair_pmids": pair_pmids,
        "orf_to_gid": orf_to_gid, "gid_to_orfs": gid_to_orfs,
    }


def parse_gene2pubmed(gid_to_orfs):
    pmids = defaultdict(set)
    rows = 0
    with gzip.open(G2P, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            c = line.rstrip().split("\t")
            if len(c) < 3 or c[0] not in core.TAX:
                continue
            gid, pmid = c[1], c[2]
            if gid not in gid_to_orfs:
                continue
            rows += 1
            for orf in gid_to_orfs[gid]:
                pmids[orf].add(pmid)
    return pmids, rows


def weighted_sample(items, weights, budget):
    w = np.asarray(weights, dtype=float)
    w[~np.isfinite(w)] = 0.0
    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        return core.sample(set(items), budget)
    p = w / w.sum()
    ids = RNG.choice(len(items), size=budget, replace=False, p=p)
    return {items[int(i)] for i in ids}


def evaluate_family(name, items, base_features, budget, specs, reps=5):
    out = {}
    for spec_name, weight_fn in specs.items():
        weights = weight_fn(base_features)
        excess, raw, null, rho = [], [], [], []
        for rep in range(reps):
            g = weighted_sample(items, weights, budget)
            z = core.graph_with_null(g, null_reps=1)
            excess.append(z["excess"]); raw.append(z["observed"]["negative"])
            null.extend(z["null_negative"]); rho.append(z["observed"]["rho"])
            print(name, spec_name, rep+1, excess[-1], flush=True)
        out[spec_name] = {
            "excess": core.summarize(excess), "raw_negative": raw,
            "null_negative": null, "rho": core.summarize(rho),
        }
    return out


def main():
    C = core.parse_costanzo()
    B = parse_biogrid_attention()
    gene_pmids, g2p_rows = parse_gene2pubmed(B["gid_to_orfs"])

    truth = C["neg"] | C["pos"]
    literature = truth & (B["lt_neg"] | B["lt_pos"])
    items = sorted(truth)
    budget = len(literature)

    pub_a = np.empty(len(items), dtype=float)
    pub_b = np.empty(len(items), dtype=float)
    com = np.empty(len(items), dtype=float)
    com_raw = np.empty(len(items), dtype=float)
    selected = np.zeros(len(items), dtype=np.int8)

    for idx, e in enumerate(items):
        a, b = e
        pa = gene_pmids.get(a, set()); pb = gene_pmids.get(b, set())
        pub_a[idx], pub_b[idx] = len(pa), len(pb)
        shared = pa & pb
        com_raw[idx] = len(shared)
        com[idx] = len(shared - B["pair_pmids"].get(e, set()))
        selected[idx] = 1 if e in literature else 0
        if (idx + 1) % 200000 == 0:
            print("features", idx+1, "/", len(items), flush=True)

    features = {
        "pub_a": pub_a, "pub_b": pub_b,
        "pop_product": (1.0 + pub_a) * (1.0 + pub_b),
        "comention": com, "comention_raw": com_raw,
    }

    actual = core.graph_with_null(literature, null_reps=5)

    uniform = []
    for rep in range(10):
        g = core.sample(truth, budget)
        z = core.graph_with_null(g, null_reps=1)
        uniform.append(z["excess"])
        print("uniform", rep+1, uniform[-1], flush=True)

    pop_specs = {
        f"alpha_{a}": (lambda F, a=a: np.power(F["pop_product"], a))
        for a in (0.25, 0.5, 1.0, 2.0)
    }
    co_specs = {
        f"gamma_{g}": (lambda F, g=g: np.power(1.0 + F["comention"], g))
        for g in (0.5, 1.0, 2.0, 4.0)
    }
    product_specs = {}
    for a in (0.25, 0.5, 1.0):
        for g in (0.5, 1.0, 2.0):
            product_specs[f"a{a}_g{g}"] = (
                lambda F, a=a, g=g: np.power(F["pop_product"], a) * np.power(1.0 + F["comention"], g)
            )

    result = {
        "definition": {
            "truth": "Costanzo significant union, P<0.05 and |epsilon|>=0.08",
            "literature": "BioGRID inclusive Low Throughput intersected with truth",
            "popularity": "NCBI gene2pubmed distinct PMID counts; (1+Pi)(1+Pj)",
            "coattention": "distinct shared PMIDs after excluding PMIDs that report the focal LT pair",
            "excess": "negative BH eigenvalues minus one degree-preserving null count",
        },
        "counts": {
            "truth_edges": len(truth), "truth_nodes": len(core.nodes(truth)),
            "literature_edges": budget, "literature_nodes": len(core.nodes(literature)),
            "mapped_orfs": len(B["orf_to_gid"]), "gene2pubmed_rows_used": g2p_rows,
            "mean_pub_a": float(pub_a.mean()), "mean_de_circularized_comention": float(com.mean()),
            "selected_mean_de_circularized_comention": float(com[selected == 1].mean()),
            "unselected_mean_de_circularized_comention": float(com[selected == 0].mean()),
        },
        "actual": actual,
        "uniform": core.summarize(uniform),
    }
    result["popularity"] = evaluate_family("popularity", items, features, budget, pop_specs, reps=5)
    result["coattention"] = evaluate_family("coattention", items, features, budget, co_specs, reps=5)
    result["product"] = evaluate_family("product", items, features, budget, product_specs, reps=4)

    # Deterministic top-k scores are deliberately included as an upper-bound diagnostic,
    # not as a generative sampler.
    top = {}
    deterministic = {
        "popularity_top": features["pop_product"],
        "coattention_top": 1.0 + features["comention"],
        "product_top": np.power(features["pop_product"], .5) * (1.0 + features["comention"]),
    }
    for name, w in deterministic.items():
        ids = np.argpartition(w, -budget)[-budget:]
        g = {items[int(i)] for i in ids}
        top[name] = core.graph_with_null(g, null_reps=3)
    result["deterministic_top_k"] = top

    (OUT / "attention_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        ("actual", "literature", actual["excess"], actual["excess"], actual["observed"]["negative"], actual["null_negative"]),
        ("uniform", "uniform", result["uniform"]["median"], f"{result['uniform']['min']}-{result['uniform']['max']}", "", ""),
    ]
    for family in ("popularity", "coattention", "product"):
        for spec, z in result[family].items():
            lines.append((family, spec, z["excess"]["median"], f"{z['excess']['min']}-{z['excess']['max']}", z["raw_negative"], z["null_negative"]))
    for name, z in top.items():
        lines.append(("deterministic", name, z["excess"], z["excess"], z["observed"]["negative"], z["null_negative"]))
    with (OUT / "attention_summary.tsv").open("w") as f:
        f.write("family\tspec\tmedian_excess\trange\traw_negative\tnull_negative\n")
        for x in lines:
            f.write("\t".join(map(str, x)) + "\n")
    print((OUT / "attention_summary.tsv").read_text(), flush=True)


if __name__ == "__main__":
    main()
