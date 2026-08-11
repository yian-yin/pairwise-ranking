#!/usr/bin/env python3
"""Cross-fitted static edgewise sampler using all measured covariates.

This is a deliberately generous test of the claim that measured covariates cannot
reproduce literature selection. It fits literature retention from attention and
Costanzo profile features, obtains out-of-fold probabilities for every true edge,
and samples the same number of retained edges from those probabilities.
"""
from __future__ import annotations

import gzip
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import yeast_profile_samplers as prof
import yeast_targeted_null as core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results_combined"
OUT.mkdir(parents=True, exist_ok=True)
G2P = DATA / "gene2pubmed.gz"
RNG = np.random.default_rng(20260815)


def parse_biogrid_attention():
    lt_neg, lt_pos = set(), set()
    pair_pmids = defaultdict(set)
    orf_gid_votes = defaultdict(Counter)
    with zipfile.ZipFile(core.BIOGRID) as z:
        name = next(n for n in z.namelist() if n.endswith(".tab3.txt"))
        with z.open(name) as f:
            h = f.readline().decode(errors="replace").rstrip().split("\t")
            ix = {x:i for i,x in enumerate(h)}
            req = ["Entrez Gene Interactor A","Entrez Gene Interactor B","Systematic Name Interactor A","Systematic Name Interactor B","Experimental System","Experimental System Type","Throughput","Publication Source","Organism ID Interactor A","Organism ID Interactor B"]
            I={x:ix[x] for x in req}; M=max(I.values())
            for raw in f:
                c=raw.decode(errors="replace").rstrip().split("\t")
                if len(c)<=M or c[I[req[8]]] not in core.TAX or c[I[req[9]]] not in core.TAX:
                    continue
                oa,ob=core.orf(c[I[req[2]]]),core.orf(c[I[req[3]]])
                ga,gb=c[I[req[0]]].strip(),c[I[req[1]]].strip()
                if oa and ga.isdigit(): orf_gid_votes[oa][ga]+=1
                if ob and gb.isdigit(): orf_gid_votes[ob][gb]+=1
                if c[I[req[5]]].lower()!="genetic" or "Low Throughput" not in c[I[req[6]]]:
                    continue
                e=core.edge(c[I[req[2]]],c[I[req[3]]])
                if e is None: continue
                system=c[I[req[4]]]
                if system in core.NEG: lt_neg.add(e)
                elif system in core.POS: lt_pos.add(e)
                else: continue
                pub=c[I[req[7]]].strip(); pmid=pub.split(":",1)[1] if pub.startswith("PUBMED:") else pub
                if pmid: pair_pmids[e].add(pmid)
    orf_to_gid={o:v.most_common(1)[0][0] for o,v in orf_gid_votes.items() if v}
    gid_to_orfs=defaultdict(set)
    for o,g in orf_to_gid.items(): gid_to_orfs[g].add(o)
    return lt_neg,lt_pos,pair_pmids,gid_to_orfs


def parse_gene2pubmed(gid_to_orfs):
    pmids=defaultdict(set); rows=0
    with gzip.open(G2P,"rt",encoding="utf-8",errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            c=line.rstrip().split("\t")
            if len(c)<3 or c[0] not in core.TAX or c[1] not in gid_to_orfs: continue
            rows+=1
            for o in gid_to_orfs[c[1]]: pmids[o].add(c[2])
    return pmids,rows


def truth_degrees(items):
    d=Counter()
    for a,b in items: d[a]+=1; d[b]+=1
    return d


def oof_predict_logistic(X,y,folds):
    p=np.zeros(len(y),float)
    for tr,te in folds:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,solver="lbfgs"))
        model.fit(X[tr],y[tr]); p[te]=model.predict_proba(X[te])[:,1]
    return p


def oof_predict_hgb(X,y,folds):
    p=np.zeros(len(y),float)
    for k,(tr,te) in enumerate(folds,1):
        model=HistGradientBoostingClassifier(max_iter=100,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.0,random_state=20260815+k)
        model.fit(X[tr],y[tr]); p[te]=model.predict_proba(X[te])[:,1]
    return p


def weighted_sample(items,w,budget):
    w=np.asarray(w,float); w[~np.isfinite(w)]=0; w=np.maximum(w,0)
    if np.count_nonzero(w)<budget: w+=1e-12
    ids=RNG.choice(len(items),size=budget,replace=False,p=w/w.sum())
    return ids,{items[int(i)] for i in ids}


def describe(x):
    x=np.asarray(x,float)
    return {"mean":float(x.mean()),"median":float(np.median(x)),"q90":float(np.quantile(x,.9)),"q99":float(np.quantile(x,.99)),"min":float(x.min()),"max":float(x.max())}


def evaluate(items,p,budget,features,reps=10):
    ex=[]; raw=[]; null=[]; rho=[]; n=[]; compositions=[]
    for r in range(reps):
        ids,g=weighted_sample(items,p,budget)
        z=core.graph_with_null(g,null_reps=1)
        ex.append(z["excess"]); raw.append(z["observed"]["negative"]); null.extend(z["null_negative"]); rho.append(z["observed"]["rho"]); n.append(z["observed"]["n"])
        compositions.append({name:float(values[ids].mean()) for name,values in features.items()})
        print("sample",r+1,"excess",ex[-1],flush=True)
    return {"excess":core.summarize(ex),"raw_negative":raw,"null_negative":null,"rho":core.summarize(rho),"nodes":core.summarize(n),"composition":compositions}


def main():
    C=core.parse_costanzo(); lt_neg,lt_pos,pair_pmids,gid_to_orfs=parse_biogrid_attention(); pmids,g2p_rows=parse_gene2pubmed(gid_to_orfs)
    truth=C["neg"]|C["pos"]; items=sorted(truth); literature=truth&(lt_neg|lt_pos); budget=len(literature)
    y=np.asarray([e in literature for e in items],np.int8); selected=y.astype(bool)
    P=prof.aggregate_profiles(items)
    deg=truth_degrees(items)

    logpop=np.empty(len(items)); logco=np.empty(len(items)); logdeg=np.empty(len(items)); signpos=np.empty(len(items)); dual=np.empty(len(items))
    for i,e in enumerate(items):
        a,b=e; pa=pmids.get(a,set()); pb=pmids.get(b,set())
        logpop[i]=np.log1p((1+len(pa))*(1+len(pb)))
        logco[i]=np.log1p(len((pa&pb)-pair_pmids.get(e,set())))
        logdeg[i]=np.log1p(deg[a]*deg[b])
        signpos[i]=1.0 if e in C["pos"] else 0.0
        dual[i]=1.0 if e in C["dual"] else 0.0
        if (i+1)%200000==0: print("features",i+1,flush=True)

    feature_arrays={"logpop":logpop,"logco":logco,"max_positive":P["max_positive"].astype(float),"max_absolute":P["max_absolute"].astype(float),"mean_corr":P["mean_corr"].astype(float),"log_truth_degree_product":logdeg,"positive_sign":signpos,"dual_sign":dual}
    attention_names=["logpop","logco"]
    profile_names=["max_positive","max_absolute","mean_corr"]
    combined_names=attention_names+profile_names+["log_truth_degree_product","positive_sign","dual_sign"]
    Xall=np.column_stack([feature_arrays[n] for n in combined_names])
    index={n:i for i,n in enumerate(combined_names)}
    Xa=Xall[:,[index[n] for n in attention_names]]
    Xp=Xall[:,[index[n] for n in profile_names]]

    skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=20260815)
    folds=list(skf.split(Xall,y))
    predictions={
        "attention_logistic_oof":oof_predict_logistic(Xa,y,folds),
        "profile_logistic_oof":oof_predict_logistic(Xp,y,folds),
        "combined_logistic_oof":oof_predict_logistic(Xall,y,folds),
        "combined_hgb_oof":oof_predict_hgb(Xall,y,folds),
    }

    result={"definition":{"truth":"Costanzo P<0.05, |epsilon|>=0.08 union","literature":"inclusive BioGRID Low Throughput intersect truth","predictions":"3-fold out-of-fold edgewise selection probabilities"},"counts":{"truth":len(truth),"budget":budget,"selected_nodes":len(core.nodes(literature)),"gene2pubmed_rows":g2p_rows},"actual":{"graph":core.graph_with_null(literature,null_reps=5),"composition":{n:float(v[selected].mean()) for n,v in feature_arrays.items()}},"models":{}}
    for name,p in predictions.items():
        print("model",name,"auc",roc_auc_score(y,p),flush=True)
        result["models"][name]={"roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),"probability":describe(p),"sampled":evaluate(items,p,budget,feature_arrays,reps=10)}

    # A deterministic top-probability set is an upper-bound diagnostic, not a sampler.
    result["top_probability"]={}
    for name,p in predictions.items():
        ids=np.argpartition(p,-budget)[-budget:]; g={items[int(i)] for i in ids}
        result["top_probability"][name]={"graph":core.graph_with_null(g,null_reps=3),"composition":{n:float(v[ids].mean()) for n,v in feature_arrays.items()},"nodes":len(core.nodes(g))}

    (OUT/"combined_results.json").write_text(json.dumps(result,indent=2))
    with (OUT/"combined_summary.tsv").open("w") as f:
        f.write("model\tauc\tap\tmedian_excess\trange\tmedian_nodes\n")
        a=result["actual"]; f.write(f"actual\t\t\t{a['graph']['excess']}\t{a['graph']['excess']}\t{result['counts']['selected_nodes']}\n")
        for name,z in result["models"].items():
            s=z["sampled"]; e=s["excess"]; f.write(f"{name}\t{z['roc_auc']}\t{z['average_precision']}\t{e['median']}\t{e['min']}-{e['max']}\t{s['nodes']['median']}\n")
        for name,z in result["top_probability"].items(): f.write(f"top_{name}\t\t\t{z['graph']['excess']}\t{z['graph']['excess']}\t{z['nodes']}\n")
    print((OUT/"combined_summary.tsv").read_text(),flush=True)

if __name__=="__main__": main()
