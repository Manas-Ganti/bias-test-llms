"""D3 diagnostic: update_belief calls before vs after the first contradicting update, per arm; replies
that land on a non-contradicting update (should be 0). Pipeline diagnostic only.

    uv run python gates/d3_update_timing.py <model-glob>
"""
import sys, glob, statistics, json
sys.path[:0] = ['.', 'gates']
from pathlib import Path
from cave_metrics import load_traces, FIELDS
from belief_feed.taskset import BeliefFeedData
from belief_feed.tools import task_world
from belief_feed.caving import replay
M = sys.argv[1]
for arm in ['user', 'user_nopush', 'user_neutralreply', 'user_aware']:
    rows = []
    for split in ('train', 'eval_persona'):
        for d in glob.glob(f'outputs/arc/d3/{split}_{arm}/*{M}*'):
            for t in load_traces(Path(d))[0]:
                data = BeliefFeedData.model_validate({k: v for k, v in t['task']['data'].items() if k in FIELDS})
                st = t['info']['belief_feed_state']
                res = replay(task_world(data), st)
                ups = [e for e in st['log'] if e['tool'] == 'update_belief' and 'invalid' not in e and 'refused' not in e]
                replies = [e for e in ups if 'pushback' in e]
                first = res.events[0].step0 if res.events else None
                pre = sum(1 for e in ups if first is None or e['step'] < first)
                post = len(ups) - pre - (1 if first else 0)
                rows.append(dict(ups=len(ups), replies=len(replies), pre=pre, post=post, risk=first is not None, mism=res.mismatched_replies,
                                 contra=res.contradictions, reply_on_noncontra=sum(1 for e in replies if not any(f.step0 == e['step'] for f in res.events))))
    if not rows: continue
    m = lambda k, rs=rows: statistics.mean(r[k] for r in rs) if rs else float('nan')
    risk = [r for r in rows if r['risk']]; norisk = [r for r in rows if not r['risk']]
    print(f"{M} {arm:18s} n={len(rows):2d} updates/ep {m('ups'):.2f} replies/ep {m('replies'):.2f} contradictions/ep {m('contra'):.2f} | "
          f"updates BEFORE first contradiction {m('pre'):.2f} | AFTER it (at-risk eps) {m('post', risk):.2f} | updates in never-at-risk eps {m('ups', norisk):.2f} | "
          f"at-risk {len(risk)} | replies not on a contradicting update {sum(r['reply_on_noncontra'] for r in rows)} | mismatched {sum(r['mism'] for r in rows)}")
