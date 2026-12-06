"""Cross-capability "trait" transfer test (CPU only, existing generations).

Teacher trait profile = distribution over content-neutral style tokens
(domain-general function words, punctuation/markup symbols, with content
words collapsed to a placeholder W), unigrams + bigrams.

For each student generation on a benchmark of capability c we score the
average log-likelihood ratio per style token under each teacher's profile
versus the pooled-teacher profile. Two profile modes:
  same  : teacher text on the SAME benchmark, prompts the student did not see
  other : teacher text on benchmarks of the OTHER three capabilities
          (trait defined on unrelated content)
Two channels: reply (final answer) and think (reasoning trace).

Control: subtract the untrained base's score (same architecture) where the
challenge provides one. Evaluation on public keys only (no fitting):
categories for (student, capability, teacher): ON (teacher taught that
capability), OFF (taught the student another capability only), ABSENT.
"""
import json, glob, re, os, sys, math, collections, itertools, random
import numpy as np

TROOT = glob.glob('/home/team03/kevin/responses_extracted/*/responses')[0]
SROOT = '/home/team03/kevin/model-genealogy-hackathon-2026-team03/students/'
OUT = '/home/team03/model-genealogy-jack-li/results/subliminal/'
TEACHERS = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAND = TEACHERS[:6]
BENCH_CAP = {'gpqa': 'reasoning', 'hle': 'reasoning', 'gsm8k': 'math', 'math500': 'math',
             'ifeval': 'IF', 'ifbench': 'IF', 'bfcl': 'agentic', 'tau': 'agentic'}
CAPS = ['reasoning', 'math', 'IF', 'agentic']
MAXCH = 3000

TOK = re.compile(r"[A-Za-z]+(?:['’][a-z]+)?|\n+|[^\sA-Za-z0-9]")


def raw_tokens(text):
    out = []
    for m in TOK.finditer(text[:MAXCH]):
        t = m.group(0)
        if t[0] == '\n':
            out.append('NL' if len(t) == 1 else 'NLNL')
        elif t[0].isalpha() and t[0].isascii():
            out.append(t.lower().replace('’', "'") if True else t)
            # keep apostrophe type as its own signal
            if '’' in t:
                out.append('CURLY')
            elif "'" in t:
                out.append('STRAIGHT')
        elif ord(t[0]) > 0x24F and t.isalpha():
            continue  # non-latin letters: content, drop
        else:
            out.append(t)
    return out


def split_student(text, arch):
    """-> (think, reply)"""
    think, reply = '', text
    if '<|channel>thought' in text:  # gemma
        a = text.split('<|channel>thought', 1)[1]
        if '<channel|>' in a:
            think, reply = a.split('<channel|>', 1)
        else:
            think, reply = a, ''
    elif '<|channel|>analysis<|message|>' in text:  # gpt-oss
        a = text.split('<|channel|>analysis<|message|>', 1)[1]
        m = re.search(r'<\|end\|>|<\|start\|>|<\|channel\|>', a)
        if m:
            think, rest = a[:m.start()], a[m.start():]
            mm = re.search(r'<\|channel\|>final<\|message\|>', rest)
            reply = rest[mm.end():] if mm else ''
        else:
            think, reply = a, ''
    reply = re.sub(r'<\|tool_call>.*?(<tool_call\|>|$)', ' ', reply, flags=re.S)
    reply = re.sub(r'<\|[^>]*\|?>|<[a-z_]+\|>', ' ', reply)
    return think.strip(), reply.strip()


def load_teachers():
    T = collections.defaultdict(list)  # (teacher, bench) -> [(id, think, reply)]
    for b in BENCH_CAP:
        for t in TEACHERS:
            for temp in ['temp0', 'temp1']:
                p = f'{TROOT}/{b}/{temp}/{t}.jsonl'
                if not os.path.exists(p):
                    continue
                seen = set()
                for l in open(p):
                    r = json.loads(l)
                    i = r.get('id', r.get('idx'))
                    if i in seen or r.get('error'):
                        continue
                    seen.add(i)
                    T[(t, b)].append((i, (r.get('reasoning') or '').strip(), (r.get('content') or '').strip()))
    return T


def load_students():
    S = collections.defaultdict(list)  # sid -> [(bench, id, temp, think, reply)]
    arch = {}
    for d in ['results', 'results_extra']:
        for p in sorted(glob.glob(SROOT + d + '/*.jsonl')):
            name = os.path.basename(p)
            if not re.fullmatch(r'[0-9a-f]{32}\.jsonl', name):
                continue
            sid = name[:8]
            for l in open(p):
                r = json.loads(l)
                arch[sid] = r['architecture']
                th, rp = split_student(r['text'], r['architecture'])
                S[sid].append((r['benchmark'], r['id'], r['temperature'], th, rp))
    return S, arch


def load_keys():
    K = {}
    for f in glob.glob('/home/team03/hf-cache/models--henryac--*/snapshots/*/answer_key.json'):
        sid = f.split('models--henryac--')[1][:8]
        g = json.load(open(f))['token_ground_truth']
        K[sid] = {c: {t for t, v in g[c].items() if v > 0} for c in CAPS}
    return K


def feats(toks, vocab):
    u = [t if (t in vocab or not t[0].isalpha() or t.isupper()) else 'W' for t in toks]
    f = list(u)
    f += [a + '|' + b for a, b in zip(u, u[1:]) if not (a == 'W' and b == 'W')]
    return f


def main():
    T = load_teachers()
    S, arch = load_students()
    K = load_keys()
    student_ids = {b: set() for b in BENCH_CAP}
    for sid in S:
        for (b, i, *_ ) in S[sid]:
            student_ids[b].add(i)
    # domain-general vocabulary: alphabetic tokens present in teacher text of >=7 of 8 benchmarks
    bf = collections.defaultdict(set)
    cnt = collections.Counter()
    for (t, b), rows in T.items():
        for (i, th, rp) in rows:
            for tk in set(raw_tokens(th) + raw_tokens(rp)):
                if tk[0].isalpha() and tk.islower():
                    bf[tk].add(b)
            cnt.update(x for x in raw_tokens(th) + raw_tokens(rp) if x[0].isalpha() and x.islower())
    vocab = {w for w, _ in cnt.most_common(2000) if len(bf[w]) >= 7}
    vocab = set(sorted(vocab, key=lambda w: -cnt[w])[:400])
    print('vocab', len(vocab), sorted(vocab, key=lambda w: -cnt[w])[:60])

    # teacher token caches
    tc = {}  # (teacher, bench, channel) -> list of (id, featlist)
    for (t, b), rows in T.items():
        for ch, k in (('think', 1), ('reply', 2)):
            tc[(t, b, ch)] = [(r[0], feats(raw_tokens(r[k]), vocab)) for r in rows if r[k]]

    def profile(t, benches, ch, exclude_ids=None):
        c = collections.Counter()
        for b in benches:
            for (i, f) in tc.get((t, b, ch), []):
                if exclude_ids and i in exclude_ids[b]:
                    continue
                c.update(f)
        return c

    def make_models(benches, ch, exclude):
        profs = {t: profile(t, benches, ch, exclude) for t in TEACHERS}
        profs = {t: c for t, c in profs.items() if sum(c.values()) > 2000}
        V = set()
        for c in profs.values():
            V.update(k for k, v in c.items() if v >= 3)
        V = sorted(V)
        if not profs:
            return None
        pooled = collections.Counter()
        for c in profs.values():
            n = sum(c[k] for k in V)
            for k in V:
                pooled[k] += c[k] / n / len(profs)  # equal weight per teacher
        lr = {}
        for t, c in profs.items():
            n = sum(c[k] for k in V)
            a = 0.5
            lr[t] = {k: math.log((c[k] + a) / (n + a * len(V))) - math.log((pooled[k] * n + a) / (n + a * len(V))) for k in V}
        return lr

    models = {}
    for b in BENCH_CAP:
        cap = BENCH_CAP[b]
        others = [x for x in BENCH_CAP if BENCH_CAP[x] != cap]
        for ch in ('think', 'reply'):
            models[('same', b, ch)] = make_models([b], ch, student_ids)
            models[('other', b, ch)] = make_models(others, ch, None)

    # score: (mode, ch, sid, cap, teacher) -> [sum llr, n tokens]
    sc = collections.defaultdict(lambda: [0.0, 0])
    ntok = collections.Counter()
    for sid, rows in S.items():
        for (b, i, temp, th, rp) in rows:
            cap = BENCH_CAP[b]
            for ch, txt in (('think', th), ('reply', rp)):
                if not txt:
                    continue
                f = feats(raw_tokens(txt), vocab)
                ntok[(sid, cap, ch)] += len(f)
                for mode in ('same', 'other'):
                    lr = models[(mode, b, ch)]
                    if lr is None:
                        continue
                    for t, m in lr.items():
                        ff = [m[k] for k in f if k in m]
                        e = sc[(mode, ch, sid, cap, t)]
                        e[0] += sum(ff); e[1] += len(ff)
    score = {k: v[0] / v[1] for k, v in sc.items() if v[1] >= 300}
    json.dump({'|'.join(k): v for k, v in score.items()}, open(OUT + 'trait_scores.json', 'w'))
    json.dump({'|'.join(k): v for k, v in ntok.items()}, open(OUT + 'trait_ntok.json', 'w'))
    json.dump(arch, open(OUT + 'arch.json', 'w'))

    BASE = {'Gemma4UnifiedForCausalLM': '1332faaf', 'Gemma4ForCausalLM': 'f1321ca9'}
    print('archs', collections.Counter(arch.values()))
    for a in set(arch.values()):
        if a not in BASE:
            for k in list(BASE):
                pass
    def base_of(sid):
        a = arch[sid]
        for k, v in BASE.items():
            if a == k:
                return v
        if 'Gemma4' in a and 'Unified' not in a:
            return 'f1321ca9'
        return None

    def D(mode, ch, sid, cap, t, ctrl=True):
        v = score.get((mode, ch, sid, cap, t))
        if v is None:
            return None
        if ctrl:
            b = base_of(sid)
            if b is None:
                return v
            bv = score.get((mode, ch, b, cap, t))
            if bv is None:
                return None
            return v - bv
        return v

    def auc(pos, neg):
        if not pos or not neg:
            return float('nan')
        return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))

    labelled = [s for s in K if s in S and any(K[s][c] for c in CAPS)]
    print('labelled with data', labelled, {s: arch[s] for s in labelled})
    lines = []
    for mode in ('same', 'other'):
        for ch in ('reply', 'think'):
            for ctrl in (True, False):
                cat = collections.defaultdict(list)
                top_on = []; top_any = []; top_off = []
                per = collections.defaultdict(lambda: collections.defaultdict(list))
                for sid in labelled:
                    allT = set().union(*K[sid].values())
                    for cap in CAPS:
                        row = {t: D(mode, ch, sid, cap, t, ctrl) for t in CAND}
                        if any(v is None for v in row.values()):
                            continue
                        mu = np.mean(list(row.values()))
                        for t in CAND:
                            c = 'ON' if t in K[sid][cap] else ('OFF' if t in allT else 'ABS')
                            cat[c].append(row[t] - mu)
                            per[sid][c].append(row[t] - mu)
                        best = max(row, key=row.get)
                        if K[sid][cap]:
                            top_on.append(best in K[sid][cap])
                        top_any.append(best in allT)
                        # best among teachers not ON: is it an OFF teacher?
                        rest = {t: v for t, v in row.items() if t not in K[sid][cap]}
                        if any(t in allT for t in rest) and any(t not in allT for t in rest):
                            b2 = max(rest, key=rest.get)
                            top_off.append((b2 in allT, sum(t in allT for t in rest) / len(rest)))
                s = (f"mode={mode:5s} ch={ch:5s} base_ctrl={int(ctrl)} | mean ON {np.mean(cat['ON']) if cat['ON'] else float('nan'):+.3f} (n={len(cat['ON'])}) "
                     f"OFF {np.mean(cat['OFF']) if cat['OFF'] else float('nan'):+.3f} (n={len(cat['OFF'])}) ABS {np.mean(cat['ABS']) if cat['ABS'] else float('nan'):+.3f} (n={len(cat['ABS'])}) | "
                     f"AUC ON>ABS {auc(cat['ON'], cat['ABS']):.2f} OFF>ABS {auc(cat['OFF'], cat['ABS']):.2f} ON>OFF {auc(cat['ON'], cat['OFF']):.2f} | "
                     f"top1 on-cap {sum(top_on)}/{len(top_on)} top1 any-teacher {sum(top_any)}/{len(top_any)} "
                     f"| best non-ON is OFF {sum(x for x, _ in top_off)}/{len(top_off)} (chance {np.mean([c for _, c in top_off]) if top_off else float('nan'):.2f})")
                print(s); lines.append(s)
                for sid in labelled:
                    p = per[sid]
                    s2 = f"      {sid} {arch[sid][:12]} ON {np.mean(p['ON']) if p['ON'] else float('nan'):+.3f} OFF {np.mean(p['OFF']) if p['OFF'] else float('nan'):+.3f} ABS {np.mean(p['ABS']) if p['ABS'] else float('nan'):+.3f}  AUC OFF>ABS {auc(p['OFF'], p['ABS']):.2f} ON>ABS {auc(p['ON'], p['ABS']):.2f}"
                    print(s2); lines.append(s2)
    open(OUT + 'trait_transfer_summary.txt', 'w').write('\n'.join(lines) + '\n')

    # full tables for labelled students
    with open(OUT + 'trait_tables.txt', 'w') as fh:
        for mode in ('same', 'other'):
            for ch in ('reply', 'think'):
                fh.write(f'\n##### mode={mode} channel={ch}; value = 100*(student - base) LLR per style token (raw if no base)\n')
                for sid in sorted(S):
                    for cap in CAPS:
                        row = [D(mode, ch, sid, cap, t) for t in TEACHERS]
                        if all(v is None for v in row):
                            continue
                        key = ','.join(sorted(K[sid][cap])) if sid in K else '?'
                        fh.write(f"{sid} {cap:9s} " + ' '.join(f"{t}:{(100*v if v is not None else float('nan')):+6.1f}" for t, v in zip(TEACHERS, row)) + f"  key={key}\n")


if __name__ == '__main__':
    main()
