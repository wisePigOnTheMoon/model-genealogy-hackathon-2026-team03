"""Tail-candidate overlap between students and teachers (CPU only).
Tests: do a student's low-probability next-token candidates match its true
teacher's low-probability candidates (logit-distillation signature)?
Outputs: results/subliminal/tail_*.{jsonl,json,txt}
"""
import json, glob, re, os, random
from collections import defaultdict
import numpy as np

TROOT = glob.glob('/home/team03/kevin/responses_extracted/*/responses')[0]
SROOT = '/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/results/'
OUT = '/home/team03/model-genealogy-jack-li/results/subliminal/'
BENCH = ['gsm8k', 'math500', 'gpqa', 'hle', 'ifeval', 'ifbench', 'bfcl', 'tau']
CAP = {'gsm8k': 'math', 'math500': 'math', 'gpqa': 'reasoning', 'hle': 'reasoning',
       'ifeval': 'IF', 'ifbench': 'IF', 'bfcl': 'agentic', 'tau': 'agentic'}
TEACH = ['beam', 'inkling', 'muse', 'ergo', 'maverick', 'nemotron']
STUD = {'378bfb1c': ('gemma', '1332faaf'), 'd0f25bd6': ('gemma', '1332faaf'),
        'd3b3835d': ('gemma', 'f1321ca9'), 'fc7a68f0': ('gemma', 'f1321ca9'),
        '397bf05a': ('gptoss', None), '5ea7dcfd': ('gptoss', None),
        'fe289b95': ('llama', None)}
BASES = {'1332faaf': 'gemma', 'f1321ca9': 'gemma'}
K = 5


def norm(s):
    t = s.replace('Ġ', ' ').replace('▁', ' ').strip(' ').lower()
    return t if t else repr(s)


def sets(cands):
    """cands: list of token strings ordered by rank (rank1 first). Returns head(1-2), tail(3-20), tail(6-20), top1."""
    n = [norm(c) for c in cands[:20]]
    head = set(n[:2])
    return head, set(n[2:20]) - head, set(n[5:20]) - head, n[0] if n else None


def jac(a, b):
    u = a | b
    return len(a & b) / len(u) if u else np.nan


def load_teacher(t):
    d = {}
    for b in BENCH:
        f = f'{TROOT}/{b}/temp0/{t}.jsonl'
        if not os.path.exists(f):
            continue
        for l in open(f):
            r = json.loads(l)
            if r.get('status') != 200:
                continue
            pid = str(r.get('id', r.get('idx')))
            if (b, pid) in d:
                continue
            try:
                lp = r['response']['choices'][0]['logprobs']['content']
            except Exception:
                lp = None
            if not lp:
                continue
            pos = []
            for e in lp[:K]:
                top = sorted(e['top_logprobs'], key=lambda x: -x['logprob'])
                pos.append(sets([x['token'] for x in top]))
            d[(b, pid)] = pos
    return d


LLAMA_RE = re.compile(r"(^|[.?!:] )(Need|Ensure|Final|Good|Let's|We'll|Could|Maybe|Probably|Should|So answer|Answer)\b")


def reply_start(fam, toks, text):
    """index of first token of the final reply, or None. Returns (idx, how)."""
    if fam == 'gemma':
        if '<|channel>' not in toks[:3]:
            return 0, 'no_thinking'
        if '<channel|>' in toks:
            return toks.index('<channel|>') + 1, 'after_thought'
        return None, 'thought_unclosed'
    if fam == 'gptoss':
        for i in range(len(toks) - 2):
            if toks[i] == 'final' and toks[i + 1] == '<|message|>':
                return i + 2, 'final_channel'
        return None, 'no_final'
    # llama-arch student: reasoning is inline with no marker. Heuristic: reply starts after the
    # last blank-line-separated paragraph that carries terse reasoning markers.
    paras = text.split('\n\n')
    last = -1
    for i, p in enumerate(paras):
        if LLAMA_RE.search(p):
            last = i
    if last < 0 or last == len(paras) - 1:
        return None, 'llama_no_boundary'
    char = len('\n\n'.join(paras[:last + 1])) + 2
    c = 0
    for i, t in enumerate(toks):
        if c >= char:
            return i, 'llama_heuristic'
        c += len(t)
    return None, 'llama_no_boundary'


def load_student(sid, fam):
    f = [x for x in glob.glob(SROOT + sid + '*.jsonl') if '.smoke.' not in x][0]
    d, how = {}, defaultdict(int)
    for l in open(f):
        if not l.strip():
            continue
        r = json.loads(l)
        if r['temperature'] != 0:
            continue
        toks = [p[0][0] for p in r['top_logprobs'] if p]
        i, h = reply_start(fam, toks, r['text'])
        how[h] += 1
        key = (r['benchmark'], str(r['id']))
        ent = {}
        if i is not None:
            ent['reply'] = [sets([c[0] for c in p]) for p in r['top_logprobs'][i:i + K]]
        ent['raw0'] = [sets([c[0] for c in p]) for p in r['top_logprobs'][:K]]
        d[key] = ent
    return d, dict(how)


def compare(sp, tp):
    """sp, tp: per-position (head, tail3, tail6, top1). Returns metric dict or None."""
    n = min(len(sp), len(tp), K)
    if n == 0:
        return None
    H = [jac(sp[i][0], tp[i][0]) for i in range(n)]
    T3 = [jac(sp[i][1], tp[i][1]) for i in range(n)]
    T6 = [jac(sp[i][2], tp[i][2]) for i in range(n)]
    C3 = [len(sp[i][1] & tp[i][1]) for i in range(n)]
    m = [sp[i][3] == tp[i][3] for i in range(n)]
    ok = [True] + [all(m[:i]) for i in range(1, n)]  # top-1 agreed at every earlier position
    sel = [i for i in range(n) if ok[i]]
    return dict(
        top1_k1=float(m[0]), head_k1=H[0], tail3_k1=T3[0], tail6_k1=T6[0], cnt3_k1=C3[0],
        head_k5=float(np.nanmean(H)), tail3_k5=float(np.nanmean(T3)), tail6_k5=float(np.nanmean(T6)),
        head_k5m=float(np.nanmean([H[i] for i in sel])), tail3_k5m=float(np.nanmean([T3[i] for i in sel])),
        tail6_k5m=float(np.nanmean([T6[i] for i in sel])), npos_k5m=len(sel))


def main():
    teachers = {t: load_teacher(t) for t in TEACH}
    keys = {}
    for s in STUD:
        k = json.load(open(glob.glob(f'/home/team03/hf-cache/models--henryac--{s}*/snapshots/*/answer_key.json')[0]))
        keys[s] = k['token_ground_truth']
    studs, align = {}, {}
    for s, fam in list((k, v[0]) for k, v in STUD.items()) + list(BASES.items()):
        studs[s], align[s] = load_student(s, fam)
    rows = []
    for s in studs:
        for (b, pid), ent in studs[s].items():
            for t in TEACH:
                tp = teachers[t].get((b, pid))
                if tp is None:
                    continue
                for al in ('reply', 'raw0'):
                    if al not in ent:
                        continue
                    m = compare(ent[al], tp)
                    if m is None:
                        continue
                    lab = None
                    if s in STUD:
                        lab = int(keys[s][CAP[b]].get(t, 0) > 0)
                    rows.append(dict(student=s, teacher=t, bench=b, cap=CAP[b], id=pid, align=al, label_cap=lab, **m))
    with open(OUT + 'tail_prompt_level.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    json.dump(dict(alignment=align, teacher_prompts_with_logprobs={t: len(teachers[t]) for t in TEACH}),
              open(OUT + 'tail_alignment_counts.json', 'w'), indent=1)
    print('alignment', json.dumps(align))
    print('rows', len(rows))


if __name__ == '__main__':
    main()
