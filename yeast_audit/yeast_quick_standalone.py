#!/usr/bin/env python3
from __future__ import annotations
import json, math, re, time, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
BG=DATA/'biogrid.zip'; CZ=DATA/'costanzo.zip'; TAX={'559292','4932'}; RNG=np.random.default_rng(20260811)
NEG={'Negative Genetic','Synthetic Growth Defect','Synthetic Lethality','Dosage Growth Defect','Dosage Lethality','Phenotypic Enhancement','Synthetic Haploinsufficiency'}
POS={'Positive Genetic','Synthetic Rescue','Dosage Rescue','Phenotypic Suppression'}
RX=re.compile(r'Y[A-P][LR]\d{3}[WC](?:-[A-Z])?',re.I)

def orf(s):
 m=RX.search((s or '').upper()); return m.group(0) if m else None

def epair(a,b):
 a,b=orf(a),orf(b)
 if not a or not b or a==b:return None
 return (a,b) if a<b else (b,a)

def nodes(E):return {x for e in E for x in e}
def induce(E,V):return {e for e in E if e[0] in V and e[1] in V}

def parse_costanzo():
 neg=set(); pos=set(); counts=Counter(); t=time.time()
 with zipfile.ZipFile(CZ) as z:
  for name in [n for n in z.namelist() if n.endswith('.txt') and '/SGA_' in n]:
   with z.open(name) as f:
    h=f.readline().decode().rstrip().split('\t'); ix={x:i for i,x in enumerate(h)}
    q,a,e,p=[ix[x] for x in ['Query Strain ID','Array Strain ID','Genetic interaction score (ε)','P-value']]
    for line in f:
     c=line.decode(errors='replace').rstrip().split('\t')
     if len(c)<=max(q,a,e,p):continue
     x=epair(c[q],c[a])
     if not x:continue
     try: eps=float(c[e]); pv=float(c[p])
     except:continue
     counts['tested']+=1
     if pv<.05 and eps<=-.08: neg.add(x); counts['neg_rows']+=1
     elif pv<.05 and eps>=.08:pos.add(x); counts['pos_rows']+=1
   print('parsed',name,'elapsed',round(time.time()-t,1),flush=True)
 dual=neg&pos
 return {'neg':neg,'pos':pos,'negx':neg-dual,'posx':pos-dual,'dual':dual,'counts':dict(counts)}

def parse_bg():
 out={k:set() for k in ['ln','lp','hn','hp']}; counts=Counter(); t=time.time()
 with zipfile.ZipFile(BG) as z:
  name=next(n for n in z.namelist() if n.endswith('.tab3.txt'))
  with z.open(name) as f:
   h=f.readline().decode(errors='replace').rstrip().split('\t'); ix={x:i for i,x in enumerate(h)}
   keys=['Systematic Name Interactor A','Systematic Name Interactor B','Experimental System','Experimental System Type','Throughput','Organism ID Interactor A','Organism ID Interactor B']
   I={k:ix[k] for k in keys}; M=max(I.values())
   for j,line in enumerate(f,1):
    c=line.decode(errors='replace').rstrip().split('\t')
    if len(c)<=M or c[I[keys[5]]] not in TAX or c[I[keys[6]]] not in TAX or c[I[keys[3]]].lower()!='genetic':continue
    x=epair(c[I[keys[0]]],c[I[keys[1]]])
    if not x:continue
    sys=c[I[keys[2]]]; th=c[I[keys[4]]]
    sg='n' if sys in NEG else 'p' if sys in POS else None
    if not sg or th not in {'Low Throughput','High Throughput'}:continue
    k=('l' if th=='Low Throughput' else 'h')+sg; out[k].add(x); counts[k+'_rows']+=1
    if j%1000000==0:print('BG',j,'elapsed',round(time.time()-t,1),flush=True)
 return out,dict(counts)

def bh(E):
 E=sorted(E); V=sorted(nodes(set(E))); n=len(V); m=len(E)
 if m==0:return {'neg':0,'rho':float('nan'),'n':n,'m':m}
 dct={v:i for i,v in enumerate(V)}; uv=np.array([(dct[a],dct[b]) for a,b in E],dtype=int)
 r=np.r_[uv[:,0],uv[:,1]]; c=np.r_[uv[:,1],uv[:,0]]
 A=sparse.csr_matrix((np.ones(2*m),(r,c)),shape=(n,n)); d=np.asarray(A.sum(1)).ravel(); rho=float(d@d/d.sum()-1); rr=math.sqrt(max(rho,1e-12))
 H=sparse.diags((rr*rr-1)+d)-rr*A
 k=min(96,n-2)
 vals=np.linalg.eigvalsh(H.toarray()) if n<=700 else np.sort(eigsh(H,k=k,which='SA',return_eigenvectors=False,tol=1e-6,maxiter=300000))
 if vals[-1]<-1e-7: raise RuntimeError('>=96 negative eigenvalues; increase k')
 return {'neg':int((vals<-1e-7).sum()),'rho':rho,'n':n,'m':m}

def sample(E,m):
 L=sorted(E); return {L[int(i)] for i in RNG.choice(len(L),m,replace=False)}
def desc(x):
 a=np.array(x); return {'values':list(map(int,a)),'median':float(np.median(a)),'mean':float(a.mean()),'min':int(a.min()),'max':int(a.max())}

def matched(G,reps=5):
 V=set.intersection(*[nodes(E) for E in G.values()]); H={k:induce(E,V) for k,E in G.items()}; m=min(map(len,H.values()))
 z={'nodes':len(V),'budget':m,'sizes':{k:len(E) for k,E in H.items()},'counts':{}}
 for k,E in H.items():z['counts'][k]=desc([bh(sample(E,m))['neg']-1 for _ in range(reps)])
 return z

def same(truth,sel,reps=10):
 act=bh(sel); u=[bh(sample(truth,len(sel)))['neg']-1 for _ in range(reps)]
 return {'truth':len(truth),'budget':len(sel),'truth_nodes':len(nodes(truth)),'selected_nodes':len(nodes(sel)),'actual_neg':act['neg'],'actual_excess':act['neg']-1,'actual_rho':act['rho'],'uniform':desc(u)}

def main():
 C=parse_costanzo(); B,bc=parse_bg(); ln,lp,hn,hp=B['ln'],B['lp'],B['hn'],B['hp']; ld=ln&lp; hd=hn&hp
 R={'definitions':{'cutoff':'P<0.05 and |epsilon|>=0.08','hybrid_throughput':'excluded','sign_systems':{'negative':sorted(NEG),'positive':sorted(POS)}},
    'source':{'costanzo':{k:len(C[k]) for k in ['neg','pos','negx','posx','dual']},'biogrid':{'ln':len(ln),'lp':len(lp),'hn':len(hn),'hp':len(hp),'ldual':len(ld),'hdual':len(hd)}}}
 R['matched_pooled']=matched({'LT':ln|lp,'HTneg':hn,'HTpos':hp})
 R['matched_neg_exclusive']=matched({'LTneg':ln-ld,'HTneg':hn-hd})
 R['matched_pos_exclusive']=matched({'LTpos':lp-ld,'HTpos':hp-hd})
 T=C['neg']|C['pos']; S=T&(ln|lp); R['same_truth_union']=same(T,S,12); R['same_truth_support']=same(induce(T,nodes(S)),S,12)
 R['same_truth_negx']=same(C['negx'],C['negx']&(ln-ld),10); R['same_truth_posx']=same(C['posx'],C['posx']&(lp-ld),10)
 (OUT/'results.json').write_text(json.dumps(R,indent=2))
 lines=[]
 for k,v in R.items():
  if k.startswith('matched_'):
   for g,s in v['counts'].items():lines.append((k,g,v['nodes'],v['budget'],s['median'],f"{s['min']}-{s['max']}"))
  elif k.startswith('same_truth_'):
   lines.append((k,'actual',v['truth_nodes'],v['budget'],v['actual_excess'],str(v['actual_excess']))); s=v['uniform']; lines.append((k,'uniform',v['truth_nodes'],v['budget'],s['median'],f"{s['min']}-{s['max']}"))
 with (OUT/'summary.tsv').open('w') as f:
  f.write('analysis\tgraph\tnodes\tbudget\tmedian_excess\trange\n')
  for x in lines:f.write('\t'.join(map(str,x))+'\n')
 print((OUT/'summary.tsv').read_text(),flush=True)
if __name__=='__main__':main()
