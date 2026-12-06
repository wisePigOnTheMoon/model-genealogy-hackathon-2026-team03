"""Sanity check: stylometric teacher classifier (trained on teacher text for prompts the students did NOT see)
applied to student generations, control-corrected by same-architecture all-zero public students. Read-only."""
import json,glob,os,sys,re,collections
import numpy as np
H=1<<18
import zlib
def feats(d):
    w=re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]|\n",d.lower().replace('\n',' \n '))
    g=w+[a+'_'+b for a,b in zip(w,w[1:])]
    v=np.zeros(H,dtype=np.float32)
    for x in set(g): v[zlib.crc32(x.encode())&(H-1)]=1.0   # binary presence (Bernoulli-ish NB)
    return v
def auc(y,p):
    y=np.array(y,bool);p=np.array(p);pos=p[y];neg=p[~y]
    return float(((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
roc_auc_score=auc
S=sys.argv[1]
MODE=sys.argv[2] if len(sys.argv)>2 else 'both'
T='/home/team03/kevin/responses_extracted/scratch-2026-12-05-1cc32c/responses'
TE=['large','beam','inkling','muse','ergo','maverick','large3','nemotron']
CAP={'reasoning':['gpqa','hle'],'math':['gsm8k','math500'],'IF':['ifeval','ifbench'],'agentic':['bfcl','tau']}
B2C={b:c for c,bs in CAP.items() for b in bs}
def clean(t):
    if MODE=='content':  # keep only the final-answer part of the student text
        for d in ('<channel|>','<|channel|>final<|message|>','</think>'):
            if d in t: t=t.split(d)[-1]
    t=re.sub(r'<\|?[a-z_/]+\|?>',' ',t); return t
# students
stu=collections.defaultdict(list)
for f in glob.glob(S+'/*.json'):
    sid=os.path.basename(f).split('__')[1][:-5]
    stu[sid]+=json.load(open(f))
arch={s:r[0]['architecture'] for s,r in stu.items()}
used=collections.defaultdict(set)
for r in stu['1332faafd21c4f19a6ed208fd74dd9dd']: used[r['benchmark']].add(r['id'])
keys={}
for f in glob.glob('/home/team03/hf-cache/models--henryac--*/snapshots/*/answer_key.json'):
    keys[f.split('--')[2].split('/')[0]]=json.load(open(f))['token_ground_truth']
print('students',len(stu),'archs',collections.Counter(arch.values()))
for s in keys: print(' public',s[:8],arch.get(s),len(stu.get(s,[])))
scores={}  # sid -> bench -> vec
for b in B2C:
    X=[];y=[]
    for ti,t in enumerate(TE):
        for tp in('temp0','temp1'):
            for l in open(f'{T}/{b}/{tp}/{t}.jsonl'):
                r=json.loads(l); i=r.get('id',r.get('idx'))
                if i in used[b] or r.get('status')!=200: continue
                tc=json.dumps(r.get('tool_calls')) if r.get('tool_calls') else ''
                d={'content':(r.get('content') or '')+' '+tc,'reasoning':r.get('reasoning') or '','both':(r.get('reasoning') or '')+'\n'+(r.get('content') or '')+' '+tc}[MODE]
                if len(d.strip())<20: continue
                X.append(d[:6000]);y.append(ti)
    y=np.array(y); cls=sorted(set(y.tolist()))
    # held-out check: even/odd doc split is not prompt-disjoint, so report only train-set size; NB with presence features
    cnt=np.zeros((len(TE),H),dtype=np.float32); n=np.zeros(len(TE))
    for d,t in zip(X,y): cnt[t]+=feats(d); n[t]+=1
    p=(cnt[cls]+0.5)/(n[cls,None]+1.0)
    # keep only features informative across teachers (drop prompt-topic words common to all or rare in all)
    lp=np.log(p); spread=lp.max(0)-lp.min(0); keep=(cnt[cls].sum(0)>=8)&(spread>0.7)
    W=np.zeros((len(TE),H),dtype=np.float32); W[cls]=np.where(keep,lp-lp.mean(0),0)
    print(b,'train docs',len(X),'classes',cls,'features kept',int(keep.sum()),flush=True)
    for s,rows in stu.items():
        D=[clean(r['text'])[:6000] for r in rows if r['benchmark']==b]
        if not D: continue
        sc=np.stack([W@feats(d)/max(1.0,(feats(d)*keep).sum()) for d in D])
        scores.setdefault(s,{})[b]=sc.mean(0)
json.dump({s:{b:v.tolist() for b,v in d.items()} for s,d in scores.items()},open(S+'/../stylo_scores_%s.json'%MODE,'w'))
# control-correct: subtract mean of all-zero public students of same architecture (fallback: median over same-arch students)
zero=[s for s,k in keys.items() if all(v==0 for c in k.values() for v in c.values()) and s in scores]
print('all-zero controls',[(s[:8],arch[s]) for s in zero])
def corr(s,b,how):
    v=scores[s][b]
    if how=='raw': return v
    same=[z for z in zero if arch[z]==arch[s] and z!=s] if how=='ctrl' else [z for z in scores if arch[z]==arch[s] and z!=s and b in scores[z]]
    if not same: return None
    return v-np.median([scores[z][b] for z in same],axis=0)
for how in('raw','ctrl','fammedian'):
    yt=[];yp=[];per=[]
    for s,k in keys.items():
        if s not in scores: continue
        for c,bs in CAP.items():
            vs=[corr(s,b,how) for b in bs if b in scores[s]]
            if not vs or any(v is None for v in vs): continue
            v=np.mean(vs,axis=0)
            for t in k[c]:
                yt.append(k[c][t]>0);yp.append(v[TE.index(t)])
            pos=[t for t in k[c] if k[c][t]>0]
            top=[TE[i] for i in np.argsort(-v)[:2]]
            per.append((s[:8],c,pos,top,np.round(v[:6],2).tolist()))
    print(f'== {how}: cells {len(yt)} positives {sum(yt)} AUC {roc_auc_score(yt,yp):.3f}' if 0<sum(yt)<len(yt) else f'== {how}: n/a {len(yt)}')
    if how!='raw':
        for p in per: print('  ',*p)
