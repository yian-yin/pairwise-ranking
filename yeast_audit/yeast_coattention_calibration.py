#!/usr/bin/env python3
"""Calibrate the co-attention sampler instead of assuming a linear weight."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import yeast_attention_samplers as att
import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_coattention"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260814)


def weighted_sample(items, weights, budget):
    w = np.asarray(weights, float)
    w[~np.isfinite(w)] = 0
    w = np.maximum(w, 0)
    if np.count_nonzero(w) < budget:
        w += 1e-12
    ids = RNG.choice(len(items), size=budget, replace=False, p=w/w.sum())
    return ids, {items[int(i)] for i in ids}


def distribution(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "q90": float(np.quantile(x,.9)), "q99": float(np.quantile(x,.99)), "max": float(x.max())}


def eval_weights(items, weights, budget, co, reps=5):
    ex=[]; raw=[]; null=[]; rhos=[]; n_nodes=[]; co_dist=[]
    for rep in range(reps):
        ids, g = weighted_sample(items, weights, budget)
        z = core.graph_with_null(g, null_reps=1)
        ex.append(z["excess"]); raw.append(z["observed"]["negative"]); null.extend(z["null_negative"])
        rhos.append(z["observed"]["rho"]); n_nodes.append(z["observed"]["n"]); co_dist.append(distribution(co[ids]))
        print(rep+1, ex[-1], n_nodes[-1], co_dist[-1]["mean"], flush=True)
    return {"excess": core.summarize(ex), "raw_negative": raw, "null_negative": null, "rho": core.summarize(rhos), "nodes": core.summarize(n_nodes), "coattention_distribution": co_dist}


def main():
    C = core.parse_costanzo()
    B = att.parse_biogrid_attention()
    pmids, rows = att.parse_gene2pubmed(B["gid_to_orfs"])
    truth = C["neg"] | C["pos"]
    items = sorted(truth)
    inclusive = truth & (B["lt_neg"] | B["lt_pos"])

    # exact-LT selection reconstructed from the official throughput field
    Bfull = core.parse_biogrid()
    exact = truth & (Bfull["ln_exact"] | Bfull["lp_exact"])

    co = np.zeros(len(items), float)
    pop = np.zeros(len(items), float)
    y_inc = np.zeros(len(items), np.int8)
    y_exact = np.zeros(len(items), np.int8)
    for i,e in enumerate(items):
        a,b=e; pa=pmids.get(a,set()); pb=pmids.get(b,set())
        co[i] = len((pa & pb) - B["pair_pmids"].get(e,set()))
        pop[i] = np.log1p((1+len(pa))*(1+len(pb)))
        y_inc[i] = e in inclusive; y_exact[i] = e in exact
        if (i+1)%200000==0: print("features",i+1,flush=True)

    result={"counts":{"truth":len(truth),"inclusive_budget":len(inclusive),"exact_budget":len(exact),"gene2pubmed_rows":rows},"actual":{},"models":{}}
    for label,sel,y in [("inclusive",inclusive,y_inc),("exact",exact,y_exact)]:
        ids_actual=np.flatnonzero(y)
        result["actual"][label]={"graph":core.graph_with_null(sel,null_reps=5),"coattention":distribution(co[ids_actual]),"nodes":len(core.nodes(sel))}

        specs={}
        for gamma in (1.0,2.0,2.5,3.0,3.1,3.5,4.0,5.0,6.0,8.0):
            specs[f"power_{gamma}"]=np.power(1+co,gamma)

        X=np.column_stack([np.log1p(co),pop])
        scaler=StandardScaler(); Xs=scaler.fit_transform(X)
        lr_co=LogisticRegression(max_iter=300,solver="lbfgs").fit(Xs[:,:1],y)
        lr_both=LogisticRegression(max_iter=300,solver="lbfgs").fit(Xs,y)
        specs["fitted_logit_co"] = np.exp(np.clip(lr_co.decision_function(Xs[:,:1]),-30,30))
        specs["fitted_logit_co_pop"] = np.exp(np.clip(lr_both.decision_function(Xs),-30,30))
        result["models"][label]={"coefficients":{"co_only":lr_co.coef_.tolist(),"co_pop":lr_both.coef_.tolist(),"scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist()},"samplers":{}}
        for name,w in specs.items():
            print(label,name,flush=True)
            result["models"][label]["samplers"][name]=eval_weights(items,w,len(sel),co,reps=5)

        # deterministic top-k, included only as a bound
        topids=np.argpartition(co,-len(sel))[-len(sel):]
        topg={items[int(i)] for i in topids}
        result["models"][label]["top_k"]={"graph":core.graph_with_null(topg,null_reps=3),"coattention":distribution(co[topids]),"nodes":len(core.nodes(topg))}

    (OUT/'coattention_results.json').write_text(json.dumps(result,indent=2))
    with (OUT/'coattention_summary.tsv').open('w') as f:
        f.write('selection\tmodel\tmedian_excess\trange\tmean_k\tmedian_nodes\n')
        for label in ['inclusive','exact']:
            a=result['actual'][label]
            f.write(f"{label}\tactual\t{a['graph']['excess']}\t{a['graph']['excess']}\t{a['coattention']['mean']}\t{a['nodes']}\n")
            for name,z in result['models'][label]['samplers'].items():
                e=z['excess']; mk=np.mean([d['mean'] for d in z['coattention_distribution']]); nn=z['nodes']['median']
                f.write(f"{label}\t{name}\t{e['median']}\t{e['min']}-{e['max']}\t{mk}\t{nn}\n")
            t=result['models'][label]['top_k']
            f.write(f"{label}\ttop_k\t{t['graph']['excess']}\t{t['graph']['excess']}\t{t['coattention']['mean']}\t{t['nodes']}\n")
    print((OUT/'coattention_summary.tsv').read_text(),flush=True)

if __name__=='__main__': main()
