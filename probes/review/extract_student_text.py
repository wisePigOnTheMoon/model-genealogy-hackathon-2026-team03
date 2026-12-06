"""Read-only: compact Kevin's student results (drop top_logprobs) into scratchpad cache."""
import json,glob,os,sys
from multiprocessing import Pool
R='/home/team03/kevin/model-genealogy-hackathon-2026-team03/students'
OUT=sys.argv[1]
def go(f):
    sub=os.path.basename(os.path.dirname(f)); sid=os.path.basename(f)[:-6]
    o=f'{OUT}/{sub}__{sid}.json'
    if os.path.exists(o): return
    rows=[]
    for l in open(f):
        r=json.loads(l)
        lp=[x[0] for x in r['token_logprob_rank']]; rk=[x[1] for x in r['token_logprob_rank']]
        rows.append(dict(benchmark=r['benchmark'],id=r['id'],temperature=r['temperature'],text=r['text'],n_tokens=r['n_tokens'],
            finish_reason=r['finish_reason'],architecture=r['architecture'],backend=r['backend'],
            mean_lp=sum(lp)/max(1,len(lp)),rank1=sum(x==1 for x in rk)/max(1,len(rk))))
    json.dump(rows,open(o,'w'))
if __name__=='__main__':
    fs=[f for d in('results','results_extra') for f in glob.glob(f'{R}/{d}/*.jsonl') if '.smoke' not in f]
    os.makedirs(OUT,exist_ok=True)
    with Pool(16) as p: p.map(go,fs,chunksize=1)
    print('done',len(fs))
