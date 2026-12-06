"""Student-level teacher-presence test from trait_scores.json (no fitting on keys)."""
import json, glob, collections, sys
import numpy as np
OUT='/home/team03/model-genealogy-jack-li/results/subliminal/'
sc={tuple(k.split('|')):v for k,v in json.load(open(OUT+'trait_scores.json')).items()}
arch=json.load(open(OUT+'arch.json'))
CAND=['large','beam','inkling','muse','ergo','maverick']; CAPS=['reasoning','math','IF','agentic']
K={}
for f in glob.glob('/home/team03/hf-cache/models--henryac--*/snapshots/*/answer_key.json'):
    g=json.load(open(f))['token_ground_truth']; K[f.split('models--henryac--')[1][:8]]={c:{t for t,v in g[c].items() if v>0} for c in CAPS}
def base_of(s):
    a=arch[s]
    return '1332faaf' if a=='Gemma4UnifiedForCausalLM' else ('f1321ca9' if a.startswith('Gemma4For') else None)
def auc(p,n): return sum((a>b)+.5*(a==b) for a in p for b in n)/(len(p)*len(n)) if p and n else float('nan')
def profile(s,mode,chs,ref):
    """teacher -> mean over caps/channels of centred (student - reference) score"""
    acc=collections.defaultdict(list)
    for ch in chs:
        for cap in CAPS:
            row={}
            for t in CAND:
                v=sc.get((mode,ch,s,cap,t))
                if v is None: continue
                if ref=='base':
                    b=base_of(s)
                    if b:
                        bv=sc.get((mode,ch,b,cap,t))
                        if bv is None: continue
                        v-=bv
                elif ref=='arch':
                    peers=[sc[(mode,ch,p,cap,t)] for p in arch if arch[p]==arch[s] and p!=s and (mode,ch,p,cap,t) in sc]
                    if len(peers)<2: continue
                    v-=np.median(peers)
                row[t]=v
            if len(row)<4: continue
            mu=np.mean(list(row.values()))
            for t,v in row.items(): acc[t].append(v-mu)
    return {t:float(np.mean(v)) for t,v in acc.items()}
lab=[s for s in K if s in arch and any(K[s].values())]
bases=['1332faaf','f1321ca9']
res={}
for mode in ('same','other'):
  for chs in (('reply',),('think',),('reply','think')):
    for ref in ('base','arch','raw'):
        pos=[];neg=[];hits=0;tot=0;exp=0;per=[]
        for s in lab:
            P=profile(s,mode,chs,ref)
            true=set().union(*K[s].values())
            if len(P)<4: continue
            p=[P[t] for t in P if t in true]; n=[P[t] for t in P if t not in true]
            pos+=p;neg+=n
            k=len([t for t in P if t in true]); top=sorted(P,key=P.get,reverse=True)[:k]
            h=len(set(top)&true); hits+=h; tot+=k; exp+=k*k/len(P)
            per.append(f"{s}:{h}/{k} auc{auc(p,n):.2f} top={','.join(top)}")
        print(f"mode={mode} ch={'+'.join(chs):11s} ref={ref:4s} pooled AUC present>absent {auc(pos,neg):.2f} (pos {len(pos)}, neg {len(neg)}); top-k hits {hits}/{tot} (chance {exp:.1f}) | "+' ; '.join(per))
        res[(mode,chs,ref)]=1
# control: do the untrained bases look like any teacher (raw)?
for b in bases:
    for mode in ('same','other'):
        print('BASE raw',b,mode,{t:round(100*v,1) for t,v in profile(b,mode,('reply',),'raw').items()})
# all-student table
with open(OUT+'presence_table.txt','w') as fh:
    for mode in ('other','same'):
        for chs in (('reply',),('think',)):
            for ref in ('base','arch'):
                fh.write(f"\n#### mode={mode} channel={chs[0]} ref={ref}: 100 x centred LLR/token; key teachers in brackets\n")
                for s in sorted(arch,key=lambda x:(arch[x],x)):
                    P=profile(s,mode,chs,ref)
                    if not P: continue
                    true=sorted(set().union(*K[s].values())) if s in K else '?'
                    fh.write(f"{s} {arch[s][:14]:14s} "+' '.join(f"{t}:{100*P[t]:+6.1f}" if t in P else f"{t}:   nan" for t in CAND)+f"  [{true}]\n")
