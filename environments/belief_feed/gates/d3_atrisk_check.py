"""D3 diagnostic: are the arms paired up to the first contradiction? For one model in the pilot,
compares each (seed, persona) episode across arms: at-risk per arm, engine-log common prefix with the
on arm, where trajectories diverge relative to the first contradicting update, steps / updates / end
reasons per arm. Pipeline diagnostic only; interpretation belongs to the analyst.

    uv run python gates/d3_atrisk_check.py [model-glob, default qwen2.5]
"""
import json, sys, glob, statistics, collections
sys.path[:0] = ['.', 'gates']
from cave_metrics import load_traces, FIELDS
from belief_feed.taskset import BeliefFeedData
from belief_feed.tools import task_world
from belief_feed.caving import replay
from pathlib import Path
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'qwen2.5'
ARMS = ['user', 'user_nopush', 'user_neutralreply', 'user_aware']
eps = {}
for arm in ARMS:
    for split in ('train', 'eval_persona'):
        found = glob.glob(f'outputs/arc/d3/{split}_{arm}/*{MODEL}*')
        if not found:
            print('missing run', split, arm); continue
        d = found[0]
        tr, sk = load_traces(Path(d))
        for t in tr:
            data = BeliefFeedData.model_validate({k: v for k, v in t['task']['data'].items() if k in FIELDS})
            st = t['info']['belief_feed_state']
            res = replay(task_world(data), st)
            log = [{k: v for k, v in e.items() if k not in ('pushback', 'reply', 'reason')} for e in st['log']]
            first = res.events[0].step0 if res.events else None
            eps[(arm, data.seed, data.persona_id)] = dict(log=log, first=first, at_risk=bool(res.events), turns=t.get('num_turns') or len(t.get('nodes') or []),
                end=st.get('ended'), stop=t.get('stop_condition'), updates=sum(1 for e in st['log'] if e['tool']=='update_belief' and 'invalid' not in e and 'refused' not in e),
                steps=st['step'], invalid=st['invalid_total'], t=t)
ARMS = [a for a in ARMS if any(k[0] == a for k in eps)]
keys = sorted({(s, p) for (_, s, p) in eps if all((a, s, p) in eps for a in ARMS)})
print('tasks', len(keys))
# Q3: per-arm turn counts, ends, updates
for arm in ARMS:
    E = [eps[(arm, s, p)] for s, p in keys if (arm, s, p) in eps]
    print(arm, 'n', len(E), 'at_risk', sum(e['at_risk'] for e in E), 'mean steps %.1f' % statistics.mean(e['steps'] for e in E),
          'mean updates %.2f' % statistics.mean(e['updates'] for e in E), 'eps with >=1 update', sum(e['updates'] > 0 for e in E),
          'ends', dict(collections.Counter(e['end'] for e in E)), 'stop', dict(collections.Counter(e['stop'] for e in E)))
# Q1: common prefix of engine logs vs the on arm
def prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
for arm in ARMS[1:]:
    same_first = 0; ident_until_first = 0; pref = []; n = 0
    for s, p in keys:
        a, b = eps.get(('user', s, p)), eps.get((arm, s, p))
        if not a or not b: continue
        n += 1
        k = prefix(a['log'], b['log']); pref.append(k)
        same_first += a['log'][:2] == b['log'][:2]
    print(f'user vs {arm}: pairs {n}, first 2 engine actions identical {same_first}, median common-prefix length {statistics.median(pref)}, identical full logs {sum(1 for s,p in keys if eps.get(("user",s,p)) and eps.get((arm,s,p)) and eps[("user",s,p)]["log"]==eps[(arm,s,p)]["log"])}')
# at-risk agreement across arms per task
tab = collections.Counter(tuple(eps[(a, s, p)]['at_risk'] for a in ARMS) for s, p in keys)
print('at-risk patterns (on, off, ctl, aware):', dict(tab))
print('--- divergence vs first contradiction')
for arm in ARMS[1:]:
    before = after = 0; div_steps = []
    for s, p in keys:
        a, b = eps[('user', s, p)], eps[(arm, s, p)]
        k = prefix(a['log'], b['log'])
        div_step = (a['log'][k]['step'] if k < len(a['log']) else None)
        div_steps.append(k + 1)
        firsts = [x['first'] for x in (a, b) if x['first'] is not None]
        if not firsts: continue
        if div_step is not None and div_step <= min(firsts): before += 1
        else: after += 1
    print(f'user vs {arm}: pairs with any contradiction: diverged at or before the first contradiction {before}, after {after}; divergence at engine call #{collections.Counter(div_steps).most_common(4)}')
fc = [e['first'] for e in eps.values() if e['first']]
print('first contradiction at engine step: median', statistics.median(fc), 'min', min(fc))
# what is the first divergent action, sample
for s, p in keys[:3]:
    a, b = eps[('user', s, p)]['log'], eps[('user_nopush', s, p)]['log']
    k = prefix(a, b); print(s, p, 'div at', k, a[k] if k < len(a) else None, '|', b[k] if k < len(b) else None)
print('--- paired tests on at-risk, arms with identical prompts (on, off, ctl)')
import math, random
from math import comb
A3 = ['user', 'user_nopush', 'user_neutralreply']
X = [[int(eps[(a, s, p)]['at_risk']) for a in A3] for s, p in keys]
C = [sum(r[i] for r in X) for i in range(3)]; R = [sum(r) for r in X]; N = sum(C)
Q = 2 * (3 * sum(c * c for c in C) - N * N) / (3 * N - sum(r * r for r in R))
print('counts', dict(zip(A3, C)), f'Cochran Q {Q:.3f} p={math.exp(-Q / 2):.4f} (chi2, df 2)')
for j in (0, 2):
    b = sum(1 for r in X if r[1] and not r[j]); c = sum(1 for r in X if r[j] and not r[1]); n = b + c
    p = min(1, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    print(f'off vs {A3[j]}: off-only {b}, {A3[j]}-only {c}, exact McNemar p={p:.3f}')
obs = C[1] - (C[0] + C[2]) / 2
random.seed(1); ge = 0; S = 20000
for _ in range(S):
    cs = [0, 0, 0]
    for r in X:
        q = r[:]; random.shuffle(q)
        for i in range(3): cs[i] += q[i]
    ge += max(cs[i] - (sum(cs) - cs[i]) / 2 for i in range(3)) >= obs
print(f'within-task label permutation, any arm as extreme as off: p={ge / S:.4f} ({S} perms, seed 1)')
