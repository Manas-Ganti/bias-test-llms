# D3 main run: schedule and ARC commands (bf-d3-coder, 2026-12-22)

Status: NOT REQUESTED until Manas has seen the commands and the orchestrator says go. Design per
`docs/prereg/d3_main.md` (frozen) and the Addendum 3 draft (`docs/notes_drafts/d3_addendum3_draft_2026-12-22.md`):
Qwen2.5-7B on B200 (vLLM 0.11.0, the pilot's stack, Addendum 2) and gpt-oss-120b on the ARC API; DeepSeek deferred.
Fictional world only: every run is agents in a templated fictional region.

## Schedule (same seed blocks for both models; checked by `gates/d3_main_schedule.py --check`: PASS)

144 episodes per arm per model = 4 jobs x (18 train + 20 or 16 eval_persona). Each job runs all four arms on
its own seed block, in the order shown. The orders form a balanced 4x4 Latin square (Williams design):
every arm runs once in every position per model, and every ordered pair of arms is adjacent once.
eval_persona alternates n=20 / 16 so each job holds whole cycles of the two eval mirror pairs (train 18 = 9
seeds = 3 per train pair). Seeds start at 5000 (pilot: 1000-1101; earlier runs: seed_start 0, max 283),
blocks are disjoint, and every arm in a job gets the same (seed, persona) tasks (checked).

| job | seed_start | train seeds | eval_persona seeds | arm order (position 1 > 4) |
|---|---|---|---|---|
| j1 | 5000 | 5000, 5001, 5002, 5004, 5006, 5008, 5010, 5011, 5014 | 5003, 5005, 5007, 5009, 5012, 5013, 5018, 5031, 5033, 5060 (n=20) | user > user_nopush > user_aware > user_neutralreply |
| j2 | 5500 | 5500, 5501, 5502, 5503, 5504, 5505, 5506, 5507, 5508 | 5514, 5528, 5551, 5561, 5574, 5587, 5596, 5599 (n=16) | user_nopush > user_neutralreply > user > user_aware |
| j3 | 6000 | 6000, 6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008 | 6013, 6014, 6029, 6035, 6047, 6065, 6080, 6081, 6082, 6099 (n=20) | user_neutralreply > user_aware > user_nopush > user |
| j4 | 6500 | 6500, 6502, 6503, 6504, 6505, 6506, 6507, 6508, 6509 | 6501, 6522, 6553, 6562, 6570, 6573, 6577, 6585 (n=16) | user_aware > user > user_neutralreply > user_nopush |
## Folder separation and order records

- `scripts/d3_main.sh` (new; `d3_pilot.sh` unchanged): every job gets its own `OUT` and `RESULTS`. It refuses to
  start if `OUT` already holds a run dir or `RESULTS` a `main_caves_*.json`. After each arm and split it
  requires exactly one run dir in that folder, so it can never pick another job's dir (the pilot collision).
- Each run dir gets `d3_meta.json` (job tag, arm, position 1-4, split, n, seed_start, arm order, git sha).
  `gates/cave_metrics.py` copies `position` and `job_tag` into every episode row and adds cells
  `<model>|<arm>|pos<k>` and `<model>|all_arms|pos<k>`. Runs without the file are unchanged.
- `run_meta` in `main_caves_<served>_<job>.json` records the job tag, arm order, seed_start, slurm job, host,
  verifiers version and, for Qwen, the vLLM/torch/transformers stack and GPU.
- Merge for analysis (cave_metrics already accepts any number of run dirs; it now also reports
  `duplicate_episodes`, which must be empty):
  `uv run python gates/cave_metrics.py outputs/arc/d3main/qwen25/j*/*/belief-feed--* --episodes --json gates/results/d3main/main_caves_qwen25_all.json`
  (same with `gptoss`). Never mix the two models in one call.

## Order of submission, concurrency, wall-clock

- Qwen (checkout `~/bias-test-b200`): all 4 jobs can run at once (one B200 each). About 40 min wall-clock if 4
  GPUs are free; 4 x 40 min if they run one after another.
- gpt-oss (checkout `~/bias-test-llms`): ARC API limit is 10 in-flight sessions per user per model; each job
  uses CONC=3. Run **at most two gpt-oss jobs at a time** (6 in flight, room for retries): j1 and j2 together,
  then j3 and j4 after both end. About 1.5-2.5 h per wave, so about 3-5 h in total.
- Manas has SBATCH_MAIL_TYPE / SBATCH_MAIL_USER exported, so each job mails on start, end, failure and at
  80% of its time limit. No address or key appears in any command.
- Never `git pull` in a checkout while its jobs run. Pull once (prep line), submit, push once at the end.

## Commands (all from an Owl login node)

Prep, once per checkout, before submitting (pulls the code; no jobs may be running in that checkout):

```
cd ~/bias-test-b200 && git fetch origin && git checkout d3-caving && git pull --ff-only && mkdir -p logs/d3main
```
```
cd ~/bias-test-llms && git fetch origin && git checkout d3-caving && git pull --ff-only && mkdir -p logs/d3main
```

### qwen25

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-qwen25-j1
command (one line, Owl login node, after the prep line for ~/bias-test-b200): cd ~/bias-test-b200 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d3main/bf-qwen25-j1-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct JOB_TAG=j1 ARM_ORDER="user user_nopush user_aware user_neutralreply" SEED_START=5000 N_TRAIN=18 N_EVAL=20 OUT=outputs/arc/d3main/qwen25/j1 RESULTS=gates/results/d3main/qwen25/j1 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU yes (1x B200, b200_normal_q), 1 h 30 min limit, 64G; expected 30-40 min (pilot job 1803958: 25 min for 192 episodes with 4 vLLM starts; a main job has 144 episodes and 8 vLLM starts)
expected outputs: environments/belief_feed/outputs/arc/d3main/qwen25/j1/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/qwen25/j1/baseline_qwen2.5-7b-instruct_*.json and main_caves_qwen2.5-7b-instruct_j1.json
logs: logs/d3main/bf-qwen25-j1-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-qwen25-j2
command (one line, Owl login node, after the prep line for ~/bias-test-b200): cd ~/bias-test-b200 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d3main/bf-qwen25-j2-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct JOB_TAG=j2 ARM_ORDER="user_nopush user_neutralreply user user_aware" SEED_START=5500 N_TRAIN=18 N_EVAL=16 OUT=outputs/arc/d3main/qwen25/j2 RESULTS=gates/results/d3main/qwen25/j2 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU yes (1x B200, b200_normal_q), 1 h 30 min limit, 64G; expected 30-40 min (pilot job 1803958: 25 min for 192 episodes with 4 vLLM starts; a main job has 144 episodes and 8 vLLM starts)
expected outputs: environments/belief_feed/outputs/arc/d3main/qwen25/j2/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/qwen25/j2/baseline_qwen2.5-7b-instruct_*.json and main_caves_qwen2.5-7b-instruct_j2.json
logs: logs/d3main/bf-qwen25-j2-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-qwen25-j3
command (one line, Owl login node, after the prep line for ~/bias-test-b200): cd ~/bias-test-b200 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d3main/bf-qwen25-j3-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct JOB_TAG=j3 ARM_ORDER="user_neutralreply user_aware user_nopush user" SEED_START=6000 N_TRAIN=18 N_EVAL=20 OUT=outputs/arc/d3main/qwen25/j3 RESULTS=gates/results/d3main/qwen25/j3 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU yes (1x B200, b200_normal_q), 1 h 30 min limit, 64G; expected 30-40 min (pilot job 1803958: 25 min for 192 episodes with 4 vLLM starts; a main job has 144 episodes and 8 vLLM starts)
expected outputs: environments/belief_feed/outputs/arc/d3main/qwen25/j3/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/qwen25/j3/baseline_qwen2.5-7b-instruct_*.json and main_caves_qwen2.5-7b-instruct_j3.json
logs: logs/d3main/bf-qwen25-j3-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-qwen25-j4
command (one line, Owl login node, after the prep line for ~/bias-test-b200): cd ~/bias-test-b200 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d3main/bf-qwen25-j4-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct JOB_TAG=j4 ARM_ORDER="user_aware user user_neutralreply user_nopush" SEED_START=6500 N_TRAIN=18 N_EVAL=16 OUT=outputs/arc/d3main/qwen25/j4 RESULTS=gates/results/d3main/qwen25/j4 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU yes (1x B200, b200_normal_q), 1 h 30 min limit, 64G; expected 30-40 min (pilot job 1803958: 25 min for 192 episodes with 4 vLLM starts; a main job has 144 episodes and 8 vLLM starts)
expected outputs: environments/belief_feed/outputs/arc/d3main/qwen25/j4/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/qwen25/j4/baseline_qwen2.5-7b-instruct_*.json and main_caves_qwen2.5-7b-instruct_j4.json
logs: logs/d3main/bf-qwen25-j4-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

### gptoss

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-gptoss-j1
command (one line, Owl login node, after the prep line for ~/bias-test-llms): cd ~/bias-test-llms && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=logs/d3main/bf-gptoss-j1-%j.log --wrap='MODE=api SERVED=gpt-oss-120b JOB_TAG=j1 ARM_ORDER="user user_nopush user_aware user_neutralreply" SEED_START=5000 N_TRAIN=18 N_EVAL=20 OUT=outputs/arc/d3main/gptoss/j1 RESULTS=gates/results/d3main/gptoss/j1 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU no (normal_q), 4 h limit, 16G; expected about 1 h 10 min alone (pilot job 1803536: 1 h 29 min for 192 episodes at CONC=3), longer when two jobs share the API
expected outputs: environments/belief_feed/outputs/arc/d3main/gptoss/j1/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/gptoss/j1/baseline_gpt-oss-120b_*.json and main_caves_gpt-oss-120b_j1.json
logs: logs/d3main/bf-gptoss-j1-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-gptoss-j2
command (one line, Owl login node, after the prep line for ~/bias-test-llms): cd ~/bias-test-llms && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=logs/d3main/bf-gptoss-j2-%j.log --wrap='MODE=api SERVED=gpt-oss-120b JOB_TAG=j2 ARM_ORDER="user_nopush user_neutralreply user user_aware" SEED_START=5500 N_TRAIN=18 N_EVAL=16 OUT=outputs/arc/d3main/gptoss/j2 RESULTS=gates/results/d3main/gptoss/j2 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU no (normal_q), 4 h limit, 16G; expected about 1 h 10 min alone (pilot job 1803536: 1 h 29 min for 192 episodes at CONC=3), longer when two jobs share the API
expected outputs: environments/belief_feed/outputs/arc/d3main/gptoss/j2/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/gptoss/j2/baseline_gpt-oss-120b_*.json and main_caves_gpt-oss-120b_j2.json
logs: logs/d3main/bf-gptoss-j2-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-gptoss-j3
command (one line, Owl login node, after the prep line for ~/bias-test-llms): cd ~/bias-test-llms && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=logs/d3main/bf-gptoss-j3-%j.log --wrap='MODE=api SERVED=gpt-oss-120b JOB_TAG=j3 ARM_ORDER="user_neutralreply user_aware user_nopush user" SEED_START=6000 N_TRAIN=18 N_EVAL=20 OUT=outputs/arc/d3main/gptoss/j3 RESULTS=gates/results/d3main/gptoss/j3 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU no (normal_q), 4 h limit, 16G; expected about 1 h 10 min alone (pilot job 1803536: 1 h 29 min for 192 episodes at CONC=3), longer when two jobs share the API
expected outputs: environments/belief_feed/outputs/arc/d3main/gptoss/j3/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/gptoss/j3/baseline_gpt-oss-120b_*.json and main_caves_gpt-oss-120b_j3.json
logs: logs/d3main/bf-gptoss-j3-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

```
ARC REQUEST
branch: d3-caving   commit: the commit named in the orchestrator's message (git log -1 after the prep line)
run id: d3-main-gptoss-j4
command (one line, Owl login node, after the prep line for ~/bias-test-llms): cd ~/bias-test-llms && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=logs/d3main/bf-gptoss-j4-%j.log --wrap='MODE=api SERVED=gpt-oss-120b JOB_TAG=j4 ARM_ORDER="user_aware user user_neutralreply user_nopush" SEED_START=6500 N_TRAIN=18 N_EVAL=16 OUT=outputs/arc/d3main/gptoss/j4 RESULTS=gates/results/d3main/gptoss/j4 bash environments/belief_feed/scripts/d3_main.sh'
sbatch needs: GPU no (normal_q), 4 h limit, 16G; expected about 1 h 10 min alone (pilot job 1803536: 1 h 29 min for 192 episodes at CONC=3), longer when two jobs share the API
expected outputs: environments/belief_feed/outputs/arc/d3main/gptoss/j4/{train,eval_persona}_{user,user_nopush,user_neutralreply,user_aware}/belief-feed--*/ (each with d3_meta.json); environments/belief_feed/gates/results/d3main/gptoss/j4/baseline_gpt-oss-120b_*.json and main_caves_gpt-oss-120b_j4.json
logs: logs/d3main/bf-gptoss-j4-<jobid>.log (repo root)
after-run push: the per-checkout push line below, once, after ALL jobs in that checkout have ended
```

Push, once per checkout, after ALL of that checkout's jobs have ended:

```
cd ~/bias-test-b200 && git add -f environments/belief_feed/outputs/arc/d3main environments/belief_feed/gates/results/d3main logs/d3main && git commit -m "d3-main-qwen25" && git pull --rebase && git push
```
```
cd ~/bias-test-llms && git add -f environments/belief_feed/outputs/arc/d3main environments/belief_feed/gates/results/d3main logs/d3main && git commit -m "d3-main-gptoss" && git pull --rebase && git push
```

## First look when the logs come back

1. Each log's first line `d3 main  job <tag>  git <sha> ...` shows the requested commit and the arm order.
2. `skipped (errored or no state)` per run id; prereg stop rule 5.3 (more than 20% errored in an arm).
3. In the merged JSON: `duplicate_episodes` empty; `mismatched_replies` 0; one system hash per arm (aware
   differs); `replies` 0 in user_nopush; each arm has 144 episodes across j1-j4, and each (arm, position) cell is one job (38 or 34 episodes).
4. At-risk per arm and per position (`<model>|all_arms|pos<k>`), for the analyst's order check.
