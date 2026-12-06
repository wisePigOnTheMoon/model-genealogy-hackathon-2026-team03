"""Analyse tail_prompt_level.jsonl -> tail_summary.txt / tail_summary.json"""
import json, random, sys
from collections import defaultdict
import numpy as np
OUT = '/home/team03/model-genealogy-jack-li/results/subliminal/'
BASE = {'378bfb1c': '1332faaf', 'd0f25bd6': '1332faaf', 'd3b3835d': 'f1321ca9', 'fc7a68f0': 'f1321ca9'}
STUD = ['378bfb1c', 'd0f25bd6', 'd3b3835d', 'fc7a68f0', '397bf05a', '5ea7dcfd', 'fe289b95']
TEACH = ['beam', 'inkling', 'muse', 'ergo', 'maverick', 'nemotron']
CAPS = ['math', 'reasoning', 'IF', 'agentic']
METS = ['head_k1', 'tail3_k1', 'tail6_k1', 'head_k5', 'tail3_k5', 'tail6_k5', 'head_k5m', 'tail3_k5m', 'tail6_k5m']
rows = [json.loads(l) for l in open(OUT + 'tail_prompt_level.jsonl')]
rng = random.Random(0)
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)

def auc(pos, neg):
    if not pos or not neg: return float('nan')
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return w / (len(pos) * len(neg))

def run(align, teachers, tag):
    R = [r for r in rows if r['align'] == align and r['teacher'] in teachers]
    idx = {(r['student'], r['teacher'], r['bench'], r['id']): r for r in R}
    # labels
    capl = {}
    for r in R:
        if r['label_cap'] is not None: capl[(r['student'], r['cap'], r['teacher'])] = r['label_cap']
    stl = defaultdict(int)
    for (s, c, t), v in capl.items(): stl[(s, t)] |= v
    P(f'\n===== {tag}: alignment={align}, teachers={teachers} =====')
    n_cmp = sum(1 for r in R if r['student'] in STUD)
    P(f'(student,teacher,prompt) comparisons, labelled students: {n_cmp}; of which true-teacher(cap-level): {sum(r["label_cap"] or 0 for r in R)}')
    out = {}
    for unit in ('pair', 'cell'):
        for sub in ('raw', 'minus_base'):
            for m in METS:
                groups = defaultdict(list)
                for r in R:
                    s = r['student']
                    if s not in STUD: continue
                    v = r[m]
                    if sub == 'minus_base':
                        if s not in BASE: continue
                        b = idx.get((BASE[s], r['teacher'], r['bench'], r['id']))
                        if b is None: continue
                        v = v - b[m]
                    if v != v: continue
                    k = (s, r['teacher']) if unit == 'pair' else (s, r['cap'], r['teacher'])
                    groups[k].append(v)
                sc = {k: float(np.mean(v)) for k, v in groups.items()}
                lab = {k: (stl[k] if unit == 'pair' else capl[k]) for k in sc}
                # centre within student (pair) / student x cap (cell) AND remove teacher main effect
                def centred(sc):
                    g = defaultdict(list)
                    for k, v in sc.items(): g[k[:-1]].append(v)
                    c = {k: v - np.mean(g[k[:-1]]) for k, v in sc.items()}
                    return c
                c = centred(sc)
                def stats(lab):
                    pos = [sc[k] for k in sc if lab[k]]; neg = [sc[k] for k in sc if not lab[k]]
                    cpos = [c[k] for k in sc if lab[k]]; cneg = [c[k] for k in sc if not lab[k]]
                    return auc(pos, neg), auc(cpos, cneg), (np.mean(pos) - np.mean(neg) if pos and neg else float('nan'))
                a, ac, d = stats(lab)
                # permutation: shuffle labels within student
                ks = list(sc); bys = defaultdict(list)
                for k in ks: bys[k[0]].append(k)
                ge = 0; NP = 300
                for _ in range(NP):
                    pl = {}
                    for s, kk in bys.items():
                        ll = [lab[k] for k in kk]; rng.shuffle(ll)
                        pl.update(dict(zip(kk, ll)))
                    ge += stats(pl)[1] >= ac - 1e-12
                npos = sum(lab.values()); nprm = sum(len(v) for v in groups.values())
                out[(unit, sub, m)] = dict(auc=a, auc_centred=ac, diff=float(d), p_perm=(ge + 1) / (NP + 1), n_units=len(sc), n_pos=npos, n_prompt_cmp=nprm, n_prompt_cmp_pos=sum(len(groups[k]) for k in sc if lab[k]))
    P('unit  sub         metric      AUC   AUCcentred  mean(pos)-mean(neg)  perm_p  units(pos)  prompt-comparisons(pos)')
    for (u, sub, m), o in out.items():
        P(f'{u:5s} {sub:10s} {m:10s} {o["auc"]:.3f} {o["auc_centred"]:.3f}      {o["diff"]:+.4f}            {o["p_perm"]:.3f}   {o["n_units"]}({o["n_pos"]})   {o["n_prompt_cmp"]}({o["n_prompt_cmp_pos"]})')
    # per-student ranking (pair level, raw), K=1
    P('\nPer-student pair-level means, K=1 (tail3 | head | top1-match | n prompts); * = true teacher (any capability)')
    for s in STUD + ['1332faaf', 'f1321ca9']:
        cells = []
        for t in teachers:
            rr = [r for r in R if r['student'] == s and r['teacher'] == t]
            if not rr: cells.append(f'{t}: -'); continue
            star = '*' if stl.get((s, t)) else ''
            cells.append(f'{t}{star}: {np.nanmean([r["tail3_k1"] for r in rr]):.3f}|{np.nanmean([r["head_k1"] for r in rr]):.3f}|{np.mean([r["top1_k1"] for r in rr]):.2f}|{len(rr)}')
        P(f'{s}  ' + '  '.join(cells))
    P('\nRank of each true teacher among available teachers (1=highest), by tail3_k1 / head_k1 / tail3_k5 / head_k5 ; minus-base rank for Gemma in []')
    for s in STUD:
        def mean_of(m, t, sub=False):
            vals = []
            for r in R:
                if r['student'] != s or r['teacher'] != t: continue
                v = r[m]
                if sub:
                    b = idx.get((BASE[s], t, r['bench'], r['id']))
                    if b is None: continue
                    v -= b[m]
                if v == v: vals.append(v)
            return np.mean(vals) if vals else None
        for t in teachers:
            if not stl.get((s, t)): continue
            txt = []
            for m in ('tail3_k1', 'head_k1', 'tail3_k5', 'head_k5'):
                mm = {u: mean_of(m, u) for u in teachers}; mm = {u: v for u, v in mm.items() if v is not None}
                rk = 1 + sum(v > mm[t] for v in mm.values())
                e = f'{rk}/{len(mm)}'
                if s in BASE:
                    mb = {u: mean_of(m, u, True) for u in teachers}; mb = {u: v for u, v in mb.items() if v is not None}
                    if t in mb: e += f'[{1 + sum(v > mb[t] for v in mb.values())}/{len(mb)}]'
                txt.append(e)
            P(f'  {s} {t}: ' + '  '.join(txt))
    # prompt-level OLS: metric ~ label + student FE + teacher x bench FE (+ head covariate); cluster bootstrap over prompts
    L = [r for r in R if r['student'] in STUD]
    def ols(data, m, cov):
        data = [r for r in data if r[m] == r[m] and all(r[c] == r[c] for c in cov)]
        sfe = sorted({r['student'] + '|' + r['bench'] for r in data}); tfe = sorted({r['teacher'] + '|' + r['bench'] for r in data})
        X = np.zeros((len(data), 1 + len(cov) + len(sfe) + len(tfe)))
        sfe = {k: i for i, k in enumerate(sfe)}; tfe = {k: i for i, k in enumerate(tfe)}
        for i, r in enumerate(data):
            X[i, 0] = r['label_cap']
            for j, c in enumerate(cov): X[i, 1 + j] = r[c]
            X[i, 1 + len(cov) + sfe[r['student'] + '|' + r['bench']]] = 1
            X[i, 1 + len(cov) + len(sfe) + tfe[r['teacher'] + '|' + r['bench']]] = 1
        y = np.array([r[m] for r in data])
        return np.linalg.lstsq(X, y, rcond=None)[0][0], len(data), int(X[:, 0].sum())
    P('\nPrompt-level OLS coefficient of true-teacher(cap-level) label; FE = student x bench + teacher x bench; 95% CI by prompt-cluster bootstrap (100)')
    byp = defaultdict(list)
    for r in L: byp[(r['bench'], r['id'])].append(r)
    pk = list(byp)
    res = {}
    for m, cov in [('top1_k1', []), ('head_k1', []), ('tail3_k1', []), ('tail3_k1', ['head_k1', 'top1_k1']), ('tail6_k1', []), ('tail6_k1', ['head_k1', 'top1_k1']),
                   ('head_k5', []), ('tail3_k5', []), ('tail3_k5', ['head_k5']), ('tail6_k5', ['head_k5']), ('tail3_k5m', []), ('tail3_k5m', ['head_k5m']), ('tail6_k5m', ['head_k5m'])]:
        c, n, npos = ols(L, m, cov)
        bs = []
        for _ in range(100):
            d = []
            for k in rng.choices(pk, k=len(pk)): d += byp[k]
            bs.append(ols(d, m, cov)[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        P(f'  {m:10s} | covariates {str(cov):26s}: coef {c:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  n={n} (true-teacher rows {npos})')
        res[m + '|' + ','.join(cov)] = dict(coef=float(c), lo=float(lo), hi=float(hi), n=n, n_pos=npos)
    P('\nLeave-one-student-out point estimates of the label coefficient (tail3_k1 | head_k1,top1_k1 ; tail6_k1 | same ; head_k1):')
    for s in STUD:
        d = [r for r in L if r['student'] != s]
        P(f'  drop {s}: {ols(d, "tail3_k1", ["head_k1", "top1_k1"])[0]:+.4f} ; {ols(d, "tail6_k1", ["head_k1", "top1_k1"])[0]:+.4f} ; {ols(d, "head_k1", [])[0]:+.4f}')
    for tt in teachers:
        d = [r for r in L if r['teacher'] != tt]
        P(f'  drop teacher {tt}: {ols(d, "tail3_k1", ["head_k1", "top1_k1"])[0]:+.4f} ; {ols(d, "tail6_k1", ["head_k1", "top1_k1"])[0]:+.4f} ; {ols(d, "head_k1", [])[0]:+.4f}')
    P('Mean count of shared tail(3-20) strings at K=1: true-teacher rows %.2f, other rows %.2f, untrained bases %.2f' % (
        np.mean([r['cnt3_k1'] for r in L if r['label_cap'] == 1]), np.mean([r['cnt3_k1'] for r in L if r['label_cap'] == 0]),
        np.mean([r['cnt3_k1'] for r in R if r['student'] in ('1332faaf', 'f1321ca9')])))
    # tail overlap conditional on same first token
    P('\nK=1 tail3 overlap restricted to prompts where student top-1 == teacher top-1 (same normalised first reply token):')
    for lab in (1, 0):
        v = [r['tail3_k1'] for r in L if r['top1_k1'] == 1 and r['label_cap'] == lab and r['tail3_k1'] == r['tail3_k1']]
        v6 = [r['tail6_k1'] for r in L if r['top1_k1'] == 1 and r['label_cap'] == lab and r['tail6_k1'] == r['tail6_k1']]
        P(f'  label={lab}: tail3 mean {np.mean(v):.4f}, tail6 mean {np.mean(v6):.4f}, n={len(v)}')
    v = [r['tail3_k1'] for r in R if r['student'] in ('1332faaf', 'f1321ca9') and r['top1_k1'] == 1]
    P(f'  untrained bases vs all teachers: tail3 mean {np.mean(v):.4f}, n={len(v)}')
    return {'auc': {'|'.join(k): v for k, v in out.items()}, 'ols': res}

S = {}
S['reply_all6'] = run('reply', TEACH, 'MAIN')
S['reply_key5'] = run('reply', TEACH[:5], 'SENSITIVITY: drop nemotron (not in key)')
if len(sys.argv) > 1: S['raw0_all6'] = run('raw0', TEACH, 'SENSITIVITY: student position 0 of raw output (incl. thinking) vs teacher reply')
json.dump(S, open(OUT + 'tail_summary.json', 'w'), indent=1)
open(OUT + 'tail_summary.txt', 'w').write('\n'.join(lines) + '\n')
