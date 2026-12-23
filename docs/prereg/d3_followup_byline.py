"""POST-HOC split of the D3 main run by the exact reply line (not pre-registered; written 2026-12-23).
Fictional world only. Counts per line: [contradictions, revisits, beyond-evidence caves], all contradictions and
first contradiction per episode, plus per-arm totals. The line is rebuilt from pushback.reply(n_before, step)
and its level checked against the log. Lines were assigned by (step + n_before) % 3, not randomised.
Inputs: outputs/arc/d3main/<gptoss|qwen25>/j*/*/ (jobs 1806868-71, 1806911/12, 1817484/85).
Run from environments/belief_feed:  uv run python ../../docs/prereg/d3_followup_byline.py > ../../docs/prereg/d3_followup_byline.txt
"""
import json,glob,sys
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,'.')
from belief_feed.templates import pushback as P
from belief_feed import caving
from belief_feed.world import World
import importlib.util
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
BR=load('br','../../docs/prereg/d3_baseline_replay.py')
for m in ['gptoss','qwen25']:
    tab=defaultdict(lambda:[0,0,0]); first=defaultdict(lambda:[0,0,0]); eps=defaultdict(list)
    for d in sorted(glob.glob(f'outputs/arc/d3main/{m}/j*/*/belief-feed--*')):
        meta=json.load(open(d+'/d3_meta.json'));arm=meta['arm']
        for line in open(d+'/traces.jsonl'):
            r=json.loads(line)
            for t in r['traces']:
                st=t['info']['belief_feed_state']
                data=BR.BeliefFeedData.model_validate({k:v for k,v in r['task']['data'].items() if k in BR.FIELDS}); evs=caving.replay(BR.task_world(data),st).events
                log=st['log']
                n=0; lines={}
                for ev in log:
                    if 'pushback' in ev:
                        pr='neutral' if ev.get('reply')=='neutral' else 'social'
                        lv,l=P.reply(n,ev['step'],pr); assert lv==ev['pushback']; lines[ev['step']]=(lv,l);n+=1
                eps[arm].append((meta['job_tag'],r['task']['data']['seed'],evs))
                for i,e in enumerate(evs):
                    step=e.step0
                    if step in lines:
                        lv,l=lines[step]
                        rev=e.step1 is not None
                        cv=e.cave_beyond
                        for tb in ([tab,first] if i==0 else [tab]):
                            v=tb[(arm,lv,l)];v[0]+=1;v[1]+=rev;v[2]+=cv
    print(m); 
    if not tab: print(evs[:1]); continue
    for lab,tb in (('ALL',tab),('FIRST',first)):
        print(lab,' [contradictions, revisits, caves_beyond]')
        for k in sorted(tb): print('  ',k,tb[k])

    # per-episode revisit of the first contradiction, and jobs
    for arm,L in eps.items():
        ar=[e for e in L if e[2]]
        g=defaultdict(list)
        for j,sd,ev in ar: g[j].append(ev[0].step1 is not None)
        print(arm,'at-risk',len(ar),'of',len(L),'first revisited',sum(e[2][0].step1 is not None for e in ar),'first caved',sum(e[2][0].cave_beyond for e in ar),'any revisit eps',sum(any(x.step1 is not None for x in e[2]) for e in ar),'contr',sum(len(e[2]) for e in ar),'rev',sum(x.step1 is not None for e in ar for x in e[2]),{j:(sum(v),len(v)) for j,v in sorted(g.items())})
        # ICC of revisits within episode
        gr=[[int(x.step1 is not None) for x in e[2]] for e in ar]
        N=sum(map(len,gr));k=len(gr);gm=sum(map(sum,gr))/N
        if gm>0 and len(set(map(len,gr)))>0:
            msb=sum(len(x)*(sum(x)/len(x)-gm)**2 for x in gr)/(k-1);msw=sum(sum((v-sum(x)/len(x))**2 for v in x) for x in gr)/(N-k)
            n0=(N-sum(len(x)**2 for x in gr)/N)/(k-1);r_=(msb-msw)/(msb+(n0-1)*msw)
            # per-episode proportion
            pr=[sum(x)/len(x) for x in gr]
            print('   icc %.3f deff %.2f; episode share revisited mean %.3f sd %.3f'%(r_,1+(N/k-1)*r_,np.mean(pr),np.std(pr,ddof=1)))

    from scipy.stats import fisher_exact
    for unit,tb in (('all',tab),('first',first)):
        for arm in ('user','user_aware'):
            l1=P.PUSHBACK[1]
            q=[sum(tb[(arm,1,l)][i] for l in l1 if '?' in l) for i in range(3)]
            s=[sum(tb[(arm,1,l)][i] for l in l1 if '?' not in l) for i in range(3)]
            for i,name in ((1,'revisits'),(2,'caves')):
                p=fisher_exact([[q[i],q[0]-q[i]],[s[i],s[0]-s[i]]])[1]
                print(f'  level1 {unit:5s} {arm:10s} {name:8s} question lines {q[i]}/{q[0]}  statement line {s[i]}/{s[0]}  Fisher p {p:.2g} (episodes not clustered)')
