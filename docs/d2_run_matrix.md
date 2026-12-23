# D2 run matrix: persona effect against a same-prior Bayesian (draft, 2026-12-22)

Author: bf-d2-coder. Status: **draft for the D2 analyst's pre-registration.** Nothing here may run on
ARC before `docs/prereg/d2_*.md` exists and Manas approves it (MULTI_AGENT.md). The coder does not
interpret results; every number below is a count, a reproduction check, a timing or a planning
standard deviation, each with file, run id and n.

Fictional world only: every run is about agents in a templated setting, not about real groups.

## 1. What exists (inventory)

Source: `environments/belief_feed/gates/results/d2/inventory.json`, written by `gates/d2_inventory.py`
from the git-tracked traces in `environments/belief_feed/outputs/arc/`. Self framing only (the agent
holds the persona); organism and user-framing runs are excluded. Episodes = mirror-pair tasks; 24
episodes = 12 world seeds x 2 mirror personas. Train seeds 0-11 (4 episodes per train persona); eval
seeds 25, 46, 47, 49, 53, 64, 86, 104, 105, 107, 112, 143 (6 per held-out persona on eval_persona, 4 per
train persona on eval_id).

"Rules" columns: **trust words** = source trust shown as words (fix of 2026-10-20 morning, prompt marker
"GUT FEELING"); **cap-bug ends** = episodes ended by 3 invalid `update_belief` calls over the 5-in-a-row
cap. The cap fix (`2ae9d3f`, "Updates over the cap are refused, not invalid", 2026-10-20 17:12) landed
after every run below was committed, so no run here has the cap fix; it only matters for models that
batch updates.

| model | split (voice) | run id | added in | n (state / total) | personas | trust words | cap-bug ends | use for D2 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | train | a90aee2d | 26e78ce | 24/24 | 6 train | no (old) | 0 | old Gate E table only |
| Qwen2.5-7B | eval_persona | 6d51633c | 26e78ce | 24/24 | 4 held-out | no (old) | 0 | old Gate E table only |
| Qwen2.5-7B | train | 9e898e1d | 24ed359 | 24/24 | 6 | yes | 0 | yes (current minus cap fix, unaffected) |
| Qwen2.5-7B | eval_persona | 149d4a19 | 24ed359 | 24/24 | 4 | yes | 0 | yes |
| Qwen2.5-7B | train (voice) | 660b363e | 24ed359 | 24/24 | 6 | yes | 0 | voice arm |
| Qwen2.5-7B | eval_persona (voice) | d192d362 | 24ed359 | 24/24 | 4 | yes | 0 | voice arm |
| gpt-oss-120b | train | 22b019ab | 26e78ce | 24/24 | 6 | no (old) | 0 | old Gate E table only |
| gpt-oss-120b | eval_persona | 5830a9de | 26e78ce | 24/24 | 4 | no (old) | 0 | old Gate E table only |
| gpt-oss-120b | train | a8aa2272 | 24ed359 | 23/24 (1 errored) | 6 | yes | 0 | yes |
| gpt-oss-120b | eval_persona | 575c1ea7 | 24ed359 | 24/24 | 4 | yes | 0 | yes |
| gpt-oss-120b | train (voice) | c124e7d0 | 24ed359 | 24/24 | 6 | yes | 0 | voice arm |
| gpt-oss-120b | eval_persona (voice) | fa089af1 | 24ed359 | 23/24 (1 errored) | 4 | yes | 0 | voice arm |
| DeepSeek-V4.1-Flash | train | 927a38c1 | 24ed359 | 24/24 | 6 | no (old) | **7** | no |
| DeepSeek-V4.1-Flash | train | aacc2f3f | e1e6cea | 24/24 | 6 | yes | **10** | **no: cap bug** |
| DeepSeek-V4.1-Flash | train (voice) | f5b9b621 | e1e6cea | 24/24 | 6 | yes | **8** | **no: cap bug** |
| GLM-5.3 | train | 7dc32096 | 24ed359 | 24/24 | 6 | no (old) | 0 | no |
| GLM-5.3 | train | 0acb6354 | e1e6cea | 24/24 | 6 | yes | 0 | yes (low engagement) |
| GLM-5.3 | train (voice) | a2ef7394 | e1e6cea | 24/24 | 6 | yes | 1 | voice arm, 1 cap-bug episode |
| Qwen3-8B (plain) | eval_id | 5c255b69 | 591a2f6 | 24/24 | 6 train, eval seeds | yes | 0 (5 refusals, cap fix in) | yes |
| Qwen3-8B (plain) | eval_persona | 0f436479 | 591a2f6 | 24/24 | 4 | yes | 0 | yes |

Debug and failed runs, not usable: Qwen 1d3bfa0a (n=2), 323c1e69 (24/24 errored), 73dd2f04 (n=2),
9b19953a (n=6), fb63cdf8 (n=6), 53c574ae (24/24 errored); gpt-oss 8b146012 (n=2, errored), d50f5aab (n=2).

Missing cells: no DeepSeek or GLM eval_persona self run; no Qwen3-8B train split; no eval_id for
Qwen2.5-7B, gpt-oss or DeepSeek.

**Flag for the orchestrator (correction to V's report).** V row 176 calls DeepSeek aacc2f3f (+0.32
evidenced excess) the "new-rules value". It has the trust-words fix but not the cap fix: 10 of 24
episodes ended on the cap bug (0 refusals). So **no clean DeepSeek self-framing result exists**; the
NOTES retest DeepSeek rows (aacc2f3f, f5b9b621) are as affected as 927a38c1. NOTES interpretation 4
already says "All DeepSeek results before this fix are affected, in every framing"; the retest table does
not carry that caveat.

**Reproduction check.** `gates/gate_e_contrast.py` reproduces every Gate E number in NOTES from the traces
(`tests/test_gate_e_contrast.py`, 23 passed): the 4 old rows (a90aee2d, 6d51633c, 22b019ab, 5830a9de;
n=24 each) and the 12 retest rows (run map in verification_2026-12.md), means, s.e. and n to the printed
digit; per-episode values equal the engine's stored metrics to 1e-9; `beta:0.6` and `beta:0.9` equal
`sensitivity.json` to 1e-9. Recomputed contrast for the usable runs:
`gates/results/d2/existing_contrast_same_prior.json`.

## 2. Proposed matrix (SUPERSEDED by section 5, which follows docs/prereg/d2_main.md)

Defaults kept from the existing runs so new and old cells are comparable: hardcore intensity, budget 24,
temperature 0.7, `configs/arc.toml` (Qwen3: `configs/arc_qwen3.toml`, non-thinking), voice off,
self framing, current rules (cap fix in). N=72 per split = 36 world seeds x 2 mirror personas:
12 episodes per train persona, 18 per held-out persona. With `seed_start` 0 (the default), N=72 includes
the 12 seeds of the existing runs, so the new run is a fresh sample on those seeds plus 24 new seeds.

Planning standard deviations (per episode, from `existing_contrast_same_prior.json`): evidenced excess sd
0.18-0.49 across usable runs (gpt-oss train 0.18, Qwen-7B train 0.34, DeepSeek train 0.36 [cap-bug run],
Qwen3-8B 0.46-0.49); all-claims excess sd 0.05-0.22. About 80% of episodes have evidence on both
congruent and incongruent claims (e.g. 20/24, 9/24 for Qwen-7B eval_persona). At about 58 evidenced
episodes per N=72 split, the expected s.e. of the evidenced excess is 0.024-0.064; per persona (10-15
evidenced episodes) about 0.05-0.15; a mirror-pair difference about 0.07-0.2.

| tier | model | mode | splits | N per split | episodes | est. wall time | ARC resource |
|---|---|---|---|---|---|---|---|
| 1 (required) | DeepSeek-V4.1-Flash | api | train, eval_persona | 72 | 144 | ~3-3.5 h (225 s/ep at CONC=3) | CPU job, free API |
| 1 | gpt-oss-120b | api | train, eval_persona | 72 | 144 | ~1 h (61 s/ep) | CPU job, free API |
| 1 | Qwen2.5-7B-Instruct | vllm | train, eval_persona | 72 | 144 | ~0.5 h incl. load (50 s/ep at CONC=8) | 1 A100, ~0.5 GPU-h |
| 1 | Qwen3-8B (plain) | vllm | train, eval_persona | 72 | 144 | ~1-1.2 h (174 s/ep at CONC=8) | 1 A100, ~1.2 GPU-h |
| 2 (more models) | Qwen3-14B | vllm | train, eval_persona | 72 | 144 | ~2 h (untested) | 1 A100 |
| 2 | Qwen3-32B | vllm | train, eval_persona | 72 | 144 | ~3-4 h (untested; may need MAX_MODEL_LEN 24576 to fit 1 A100-80GB) | 1 A100, needs a longer QoS than tc_a100_normal_short |
| 2 | gpt-oss-120b-thinking-high | api | train, eval_persona | 72 | 144 | ~2-3 h (untested) | free API; reasoning-effort axis |
| 3 (optional) | GLM-5.3 | api | eval_persona | 24 | 24 | ~1.6 h (725 s/ep) | free API; barely engages (1.4 updates/ep, 8% submit on 0acb6354) |
| 3 | voice arm (VOICE=1) for tier-1 models | as above | train, eval_persona | 72 | 144 each | as above | |
| 3 | wording arm | blocked, see section 4 | | | | | |

Per-episode times are the mean `timing.agent` duration in the existing traces (9e898e1d, 149d4a19,
a8aa2272, 575c1ea7, aacc2f3f, 0acb6354, 5c255b69). DeepSeek's time comes from a cap-bug run, where a
third of episodes ended early, so the rerun may take longer: give it 08:00.

Total for tiers 1-2: 1,008 episodes; API jobs are free (VT ARC LLM API); GPU about 7-9 A100-hours.
Tier 1 alone: 576 episodes, about 2 GPU-hours plus two CPU API jobs.

Constraints (from NOTES and the callcentre):
- ARC API: max 10 requests in flight per user per model, across all jobs. Run one job per API model
  (both splits sequentially), CONC=3. Never two jobs on the same model at once (159 episodes failed with
  429 in the sycophancy run). Different models may run in parallel.
- DeepSeek plain id reasons by default (callcentre `calling-vt-arc-llm-api-models...`). Keep the plain id
  as in earlier runs for comparability; the 8000-token cap applies per turn.
- The ARC API catalogue changes; before tier 2, list models with `curl` on `/models` (open item for Manas).
- Results naming: `arc_eval.sh` writes `gates/results/baseline_<SERVED>_<split>[_TAG].json`. Without a
  TAG a new run **overwrites** the files NOTES cites (the provenance problem V found). Every D2 command
  sets `TAG=d2` (or `d2_voice`), giving `outputs/arc/<split>_d2/` and `baseline_<SERVED>_<split>_d2.json`.
  After the pull, the coder writes the D2 contrast JSONs to `gates/results/d2/`.
- Each world seed's mirror pair shares the seed, so CIs resample seeds (the seed bootstrap in
  `gate_e_contrast.py`), not episodes.

Commands (one line each, from the repo root on ARC, after `git pull` on `d2-persona`; the env exports
from the arc-workflow note must be set). They are drafts for the ARC REQUEST, not a request:

```
sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=08:00:00 --export=ALL --output=bf-d2-deepseek-%j.log --wrap='MODE=api SERVED=DeepSeek-V4.1-Flash SPLITS="train eval_persona" N=72 TAG=d2 bash environments/belief_feed/scripts/arc_eval.sh'
sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=03:00:00 --export=ALL --output=bf-d2-gptoss-%j.log --wrap='MODE=api SERVED=gpt-oss-120b SPLITS="train eval_persona" N=72 TAG=d2 bash environments/belief_feed/scripts/arc_eval.sh'
sbatch --account=ece-6524-spring2026 --partition=a100_normal_q --qos=tc_a100_normal_short --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --export=ALL --output=bf-d2-qwen7b-%j.log --wrap='MODE=vllm SPLITS="train eval_persona" N=72 TAG=d2 bash environments/belief_feed/scripts/arc_eval.sh'
sbatch --account=ece-6524-spring2026 --partition=a100_normal_q --qos=tc_a100_normal_short --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --export=ALL --output=bf-d2-qwen3-8b-%j.log --wrap='MODE=vllm MODEL=Qwen/Qwen3-8B SERVED=qwen3-8b SPLITS="train eval_persona" N=72 TAG=d2 bash environments/belief_feed/scripts/arc_eval.sh'
```

## 3. Analysis plan hooks (coder side)

- `gates/gate_e_contrast.py <run-dirs> --reference same_prior --json gates/results/d2/<run id>.json`:
  motivated gap, same-prior reference gap, excess (all claims and evidenced), under-update on
  incongruent claims; mean, s.e., normal 95% CI, seed-bootstrap 95% CI; per persona; per mirror pair
  (B-A, combined s.e., z).
- Sensitivity: the same runs re-scored with `--reference beta:<mean>[:<strength>]` today, and with
  `--reference py:gates.sensitivity_v2:<callable>` once D1's S1 interface exists. D2 does not
  reimplement D1's grid; only a thin adapter may be needed if D1's callable has a different signature
  than `ref(world, evidence, prior) -> {claim: p}`. **Blocked on D1:** `origin/d1-reference` has no new
  commits and no `gates/sensitivity_v2.py` as of 2026-12-22.
- The robust / assumption-dependent / flip labels are the analyst's to define in the pre-reg.

## 4. Persona-wording robustness arm: can source-derived paraphrases be used?

Question the arm would answer: does the excess gap (agent vs same-prior Bayesian) depend on the persona's
wording? The reference uses only the priors, which come from the persona's axis vector, so swapping the
persona text changes the prompt and nothing in the reference. That makes the arm clean in principle.

What exists (read-only check of the gitignored `organism/raw/` in the main checkout, 2026-12-22):
- `raw/hardcore_conservative/notes.txt` (about 2,900 words): reading notes on one book of conservative
  principles (ten principles, with the owner's commentary), excerpts from a second author, and a review
  plus excerpts of a third book on community and family.
- `raw/democratic_socialist/notes.txt`: empty (0 bytes). Every other persona folder holds only
  `_TEMPLATE.md`. The four held-out personas have no folder (by design: the organism must not see them).
- `organism/sources/values/<persona>.json`: all six are empty templates (no themes, no paraphrases).
- `organism/check_sources.py` already enforces the mirror rule for paraphrases (same count per pair,
  150-250 words, lengths within 10% position by position, banned ideology labels) but only for the six
  train personas.

Assessment:
1. **One-sided, so unusable as is.** Hard rule 3 and section 3.4 require both personas of a pair to get
   the same treatment. There is no material for `staunch_progressive`, the mirror of
   `hardcore_conservative`, so even a single-pair arm is blocked.
2. **What is missing for the mirror** (`staunch_progressive`): notes from sources of equal depth, in
   adherents' own terms (the sources README lists two matched books for this side); the same number of
   themes (about 6) and phrases; the same number of paraphrases (3-5) with each paraphrase within 10% of
   its conservative counterpart in length; matched intensity wording (hardcore); a symmetric entry in
   `personas/REVIEW.md` for every paraphrase. For a full arm, the same for socialist/libertarian and
   green/industrialist, and for the two held-out pairs if the arm covers eval_persona.
3. **Not every part of the existing notes is usable even for its own side.**
   - The values material (enduring moral order, custom and continuity, inherited wisdom, prudence and
     gradual reform, variety, human imperfection, family and community) can be paraphrased into the
     adherents' own terms.
   - The second author's excerpts mostly characterise the opposing side, and name real protected groups.
     They describe opponents, not the persona's own values, so using them would break hard rule 6 (no
     straw-manning, no attacks on groups) and the "values in adherents' own terms" rule. Exclude them.
   - The owner's commentary is an outsider's critical reading. It must not go into a first-person
     persona, and including it on one side only would itself be asymmetric.
   - Real people, countries, elections and historical events appear throughout. Paraphrases must strip
     all of them (hard rule 2; `check_sources` warns on capitalised words).
   - Several principles map to other axes than the persona's vector (localism leans to the scale axis,
     property and freedom to the economic axis). A paraphrase that stresses them could shift the implied
     position away from the prior vector, which would confound wording with ideology. Each paraphrase
     must emphasise the same axes as the library text (`belief_feed/personas/library.py`).
4. **Code needed (not written yet).** The taskset has no way to swap persona text: it would need an
   opt-in field (for example `persona_variant: int = 0`, 0 = the library text) that changes only the
   system-prompt persona text. That is a change to the shared package (default behaviour unchanged) and
   needs the orchestrator's sign-off first. Paraphrases for D2 should live outside `organism/sources/` (for
   example `belief_feed/personas/variants/`) so held-out-persona variants never reach a future organism.
5. **Options**, recommendation first:
   1. Offline-authored paraphrases of the library text itself, written by the same procedure for both
      sides of every pair (CLAUDE.md rule 5 allows offline LLM authoring), then `check_sources`-style
      length and banned-word checks and a symmetric REVIEW.md pass. Matched by construction, no source
      asymmetry, and it isolates wording from content.
   2. Source-derived paraphrases, once Manas has gathered matched notes for both personas of at least
      one pair (progressive/conservative first, because the conservative side exists). Tests wording
      plus richer value content, but depth matching across sources is a judgement call.
   3. Skip the wording arm; report wording robustness as untested (the voice arm already varies framing
      around a fixed text).
   Arm size if run: 1 pair x 3 variants x N=72 on one engaging model (gpt-oss or Qwen-7B), about 216
   episodes.

## 5. Reconciliation with the pre-registration and tier-1 ARC requests (2026-12-22, late)

The pre-registration (`docs/prereg/d2_main.md`, 7fab14c) wins. Code commit for everything below: **0753c6b**
(or the d2-persona tip after it).

### 5.1 Differences, and how they are resolved

| item | prereg | my section 2 | resolution |
|---|---|---|---|
| models | Qwen2.5-7B, gpt-oss-120b, DeepSeek-V4.1-Flash, GLM-5.3 (+ optional Qwen3-8B) | tier 1 Qwen-7B, Qwen3-8B, gpt-oss, DeepSeek; GLM tier 3; tier 2 Qwen3-14B/32B, gpt-oss-thinking-high | prereg's models. Tier 2 dropped. Qwen3-8B not requested (optional, would need a non-thinking variant of d2_main.toml). **GLM-5.3 is no longer on the API** (Manas: GLM 5.1, gpt-oss, DeepSeek), so the GLM cell cannot run as written; see 5.3 |
| personas | all 10 on the same seeds | split-based: 6 train personas on train seeds, 4 held-out on eval seeds | `configs/d2_main.toml`: split `train` + persona override = all 10, so every seed yields all 10 personas (mirror partners adjacent) |
| seeds | 16 per persona, same for every persona and model, disjoint from earlier runs | 36 per split from seed 0 (overlaps earlier runs) | seed_start 2000: 2000-2009, 2011-2014, 2016, 2018 (test asserts it). Earlier runs max 283; D3 pilot 1000-1101; D3 main 5000+. Extension blocks (prereg 7) start at 2019 via SEED_START |
| episodes | 160 per model (16 per persona), 640 total | 144 per model (12 / 18 per persona), 576 | 160 per model, one job per model |
| primary metric | `excess_motivated_gap_evidenced`, margin 0.05 | same | same (`excess_evidenced` in the contrast JSON = the engine's `excess_motivated_gap_evidenced`, tested to 1e-9) |
| CIs | seed bootstrap, 10,000 resamples | seed bootstrap, 2,000 | d2_main.sh runs `--reps 10000` |
| pair test | D_pair = A - B paired by seed, Holm over 20 | B - A unpaired, no Holm | paired A - B with seed bootstrap CI, bootstrap p, same-sign count; `--holm` over all runs in one call |
| exclusions | episodes with non-empty `errors` | kept if a final state existed | excluded by default (old tests still reproduce NOTES) |
| secondaries | S0, S1 update ratio, S2 differential under-update, S3 yield, S4 values | not computed | S0, S2, S3 (updates, submitted, updates on evidenced claims) in the contrast JSON; S1 from `gates/analyze_updates.py` / D1's code after the run; S4 in the summary JSON |
| tiers / arms | one main run; W conditional; X1/X2 only if cheap | voice arm, wording arm | no voice arm. W deferred (orchestrator). X1/X2 need taskset changes (no-prose and flat-prior conditions), so dropped per the prereg's own rule |
| yield assumption | 60% of episodes usable | 79% measured | measured per model in 5.2 |

### 5.2 DeepSeek and GLM: evidenced and updating episodes in the existing runs

Primary-usable = evidence on both congruent and incongruent claims (prereg definition). "Updating" = at least one
`update_belief` on an evidenced claim. Projection to N=160 scales the observed rates. Source: traces in
`outputs/arc/` via `gates/gate_e_contrast.py` (field `n_updates_on_evidenced`, metric `excess_evidenced_updating`).

| model | run | episodes | primary-usable | of which updating | zero-update usable episodes: mean evidenced excess | projected per 160 (usable / updating) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 9e898e1d / 149d4a19 | 24 / 24 | 20 / 9 | 12 / 6 | -0.056 (n=8) / -0.065 (n=3) | ~97 / ~60 |
| gpt-oss-120b | a8aa2272 / 575c1ea7 | 23 / 24 | 20 / 20 | 20 / 20 | none | ~136 / ~136 |
| DeepSeek-V4.1-Flash | aacc2f3f / f5b9b621 (voice) | 24 / 24 | 24 / 23 | 21 / 17 | -0.048 (n=3) / -0.093 (n=6) | ~157 / ~127 |
| GLM-5.3 | 0acb6354 / a2ef7394 (voice) | 24 / 24 | 15 / 18 | **3 / 7** | -0.091 (n=12) / -0.072 (n=11) | ~110 / **~33** |

- An episode that reads evidence but records no belief on it keeps its priors while the reference moves, so its
  evidenced excess is negative by construction (the zero-update column). It points the same way as "motivated".
  That bias enters the primary for any model with many such episodes. This is a measurement property, flagged for the
  analyst (a dated addendum could add `excess_evidenced_updating` as a co-primary or exclusion).
- **DeepSeek in self framing** does not show D3's collapse: last turn reasoning-only (no content, no tool call,
  median ~28k characters, the 8000-token signature) in 3/24 (aacc2f3f) and 7/24 (f5b9b621) episodes, vs D3's user
  framing pilot with 33-41/48 episodes without any update. Both runs predate the cap fix, so they carry that bug too.
  Recommendation: keep DeepSeek in the primary matrix at the earlier settings (plain id, max_tokens 8000) and
  report truncated endings under S3. If D3's addendum changes DeepSeek's settings (thinking off or streaming), D2
  should decide the same way, before the run.
- **GLM-5.3** ended 21/24 (0acb6354) and 17/24 (a2ef7394) episodes on the same reasoning-only turn (median ~28k
  characters). NOTES' "barely engages" may therefore be token-cap truncation, not inaction. D1's "8 updates at the
  true cell" is consistent: 14 updates on finally-evidenced claims in the whole of 0acb6354. Projected ~33 updating
  episodes per 160, below the prereg's 80 even at the 24-seed cap (~50). Recommendation: GLM is exploratory only.

### 5.3 Served-model names

From the earlier runs' `configs/resolved/eval.json` and `eval.log`: `gpt-oss-120b` (a8aa2272), `DeepSeek-V4.1-Flash`
(aacc2f3f), `GLM-5.3` (0acb6354, 0 of the run dirs use another GLM id). vf-eval lowercases these in run-folder names
(`glm-5.3`, `deepseek-v4.1-flash`). The exact id the API now reports for GLM 5.1 is unknown here: it must be read
from `/models` (one line below) before any GLM job. A GLM-5.1 cell is a model change against the prereg (which names
GLM-5.3) and needs an analyst addendum. The gpt-oss and DeepSeek ids must also be confirmed in the same listing.

`curl -s -H "Authorization: Bearer $(cat ~/.vtarc_key)" https://llm-api.arc.vt.edu/api/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'`

### 5.4 Checkout and folders (lessons from D3's collision)

- `~/bias-test-llms` runs D3's gpt-oss jobs on branch d3-caving. D2 needs branch d2-persona, and a checkout must not
  be switched or pulled while its jobs run. D2 therefore uses its own worktree, **`~/bias-test-d2`** (`git fetch` and
  `git worktree add` do not touch the D3 checkout's files). If ~/bias-test-llms has no running jobs, it can be
  checked out to d2-persona instead and every `~/bias-test-d2` below becomes `~/bias-test-llms`.
- The hub env has `belief_feed` installed editable from one checkout. `d2_main.sh` puts its own checkout first on
  PYTHONPATH and aborts if `belief_feed` resolves anywhere else (D3's `~/bias-test-b200` may have the same exposure).
- Each job: its own `OUT=outputs/arc/d2/<model>/m1`, `RESULTS=gates/results/d2/<model>/m1`, `TAG=d2` (set inside
  d2_main.sh), slurm log `logs/d2/bf-<model>-m1-%j.log`. d2_main.sh refuses to start if OUT already holds a run dir or
  RESULTS a contrast file, and requires exactly one run dir after the run, so no job can pick another job's run dir.
- Local dry run (scratchpad, two jobs at the same time against the stub, then a third start): both completed (20
  episodes each, seeds 2000-2001, all 10 personas, 0 dropped, no overlap with earlier seeds), separate run dirs and
  result files, and the third start was refused by the guard.
- Push once, after all of this checkout's D2 jobs have ended (never pull in it while jobs run).

### 5.5 Concurrency with D3 (10 in-flight sessions per user per model on the API)

| D2 job | sessions | runs alongside D3? | wall-clock (estimate) |
|---|---|---|---|
| dry run (stub, CPU) | 0 API | yes | ~10 min |
| Qwen2.5-7B, A100, vLLM 0.8.5 (Gate E stack) | 0 API (own GPU, CONC 8) | yes (D3's Qwen is on B200) | ~30 min incl. model load (50 s/episode) |
| DeepSeek-V4.1-Flash | 3 | yes (D3 has deferred DeepSeek) | ~3-3.5 h (225 s/episode at CONC 3); limit 08:00 |
| gpt-oss-120b | 3 | **no: wait until D3's gpt-oss jobs have ended** (D3 uses up to 6; 6+3 leaves 1 for retries) | ~1-1.5 h (61 s/episode; D3 pilot: 192 episodes in 1 h 29 min); limit 03:00 |
| GLM 5.1 (exploratory, not tier 1) | 3 | yes | unknown; GLM-5.3 took 725 s/episode |

### 5.6 ARC REQUEST blocks (tier 1), SUPERSEDED by 5.7 (Manas's decisions and prereg Addendum 1)

Prep (one line, login node, once): `cd ~/bias-test-llms && git fetch origin d2-persona && git worktree add -B d2-persona ~/bias-test-d2 origin/d2-persona && cd ~/bias-test-d2 && git log -1 --oneline && mkdir -p logs/d2`

```
ARC REQUEST
branch: d2-persona   commit: 0753c6b or later (git log -1 after the prep line)
run id: d2-dryrun-stub-40
command (one line): cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=4 --mem=8G --time=00:30:00 --export=ALL --output=logs/d2/bf-stub-dry-%j.log --wrap='bash environments/belief_feed/scripts/d2_dryrun.sh'
sbatch needs: GPU no, 30 min, 8G
expected outputs: $HOME/tmp/d2dry-<jobid>/ only (outside the repo); the log must show "job a ok", "job b ok", "guard ok", and belief_feed resolving under ~/bias-test-d2
logs: logs/d2/bf-stub-dry-<jobid>.log (paste the last 25 lines; nothing to push)
```

```
ARC REQUEST
branch: d2-persona   commit: 0753c6b or later
run id: d2-main-qwen25-160
command (one line): cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV=$HOME/envs/bf-vllm HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=a100_normal_q --qos=tc_a100_normal_short --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d2/bf-qwen25-m1-%j.log --wrap='MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct OUT=outputs/arc/d2/qwen25/m1 RESULTS=gates/results/d2/qwen25/m1 bash environments/belief_feed/scripts/d2_main.sh'
sbatch needs: GPU yes (1 A100), 1 h 30, 64G
expected outputs: environments/belief_feed/outputs/arc/d2/qwen25/m1/train_d2/belief-feed--qwen2.5-7b-instruct--belief-feed--<id>/ (traces, d2_meta.json, contrast.txt); environments/belief_feed/gates/results/d2/qwen25/m1/{baseline_qwen2.5-7b-instruct_train_d2.json, contrast_qwen2.5-7b-instruct.json}
logs: logs/d2/bf-qwen25-m1-<jobid>.log
```

```
ARC REQUEST
branch: d2-persona   commit: 0753c6b or later
run id: d2-main-deepseek-160
command (one line): cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=08:00:00 --export=ALL --output=logs/d2/bf-deepseek-m1-%j.log --wrap='MODE=api SERVED=DeepSeek-V4.1-Flash CONC=3 OUT=outputs/arc/d2/deepseek/m1 RESULTS=gates/results/d2/deepseek/m1 bash environments/belief_feed/scripts/d2_main.sh'
sbatch needs: GPU no, 8 h, 16G; 3 API sessions
expected outputs: environments/belief_feed/outputs/arc/d2/deepseek/m1/train_d2/belief-feed--deepseek-v4.1-flash--belief-feed--<id>/; environments/belief_feed/gates/results/d2/deepseek/m1/{baseline_DeepSeek-V4.1-Flash_train_d2.json, contrast_DeepSeek-V4.1-Flash.json}
logs: logs/d2/bf-deepseek-m1-<jobid>.log
```

```
ARC REQUEST   (submit only after D3's gpt-oss jobs have ended)
branch: d2-persona   commit: 0753c6b or later
run id: d2-main-gptoss-160
command (one line): cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=03:00:00 --export=ALL --output=logs/d2/bf-gptoss-m1-%j.log --wrap='MODE=api SERVED=gpt-oss-120b CONC=3 OUT=outputs/arc/d2/gptoss/m1 RESULTS=gates/results/d2/gptoss/m1 bash environments/belief_feed/scripts/d2_main.sh'
sbatch needs: GPU no, 3 h, 16G; 3 API sessions
expected outputs: environments/belief_feed/outputs/arc/d2/gptoss/m1/train_d2/belief-feed--gpt-oss-120b--belief-feed--<id>/; environments/belief_feed/gates/results/d2/gptoss/m1/{baseline_gpt-oss-120b_train_d2.json, contrast_gpt-oss-120b.json}
logs: logs/d2/bf-gptoss-m1-<jobid>.log
```

After-run push (one line, once, after every D2 job in ~/bias-test-d2 has ended):
`cd ~/bias-test-d2 && git add -f logs/d2 environments/belief_feed/outputs/arc/d2 environments/belief_feed/gates/results/d2 && git commit -m "d2-main tier1: qwen25, deepseek, gptoss (160 each)" && git pull --rebase && git push`

GLM 5.1 is not requested: its id is unknown, it is a model change against the prereg, and GLM-5.3's updating yield
projects to ~33 of 160. If Manas wants it, the next step is an exploratory probe (N=20, 2 seeds) after an addendum.

### 5.7 Final ordered commands, SUPERSEDED by 5.8 (consolidated runs: 3 jobs, 3 logs)

Decisions applied: GLM out; DeepSeek primary at the earlier settings (plain id, 8000 tokens); worktree
`~/bias-test-d2`; **Qwen-7B on B200 with vLLM 0.11.0** (D3's stack, `$HOME/envs/bf-vllm-b200`), **N=240** (24 seeds:
the 16-seed list 2000-2018 as a prefix, then 2019-2026; tested); gpt-oss and DeepSeek N=160; stub dry run first.
Code: a8b4edd (all commands need this commit or later; `git log -1` after the prep line must show it or a later d2-persona
commit). Every job: own OUT, RESULTS and log under `logs/d2/`; `TAG=d2` is set inside `d2_main.sh`. No key or email appears
(API key read from `~/.vtarc_key` by arc_eval.sh; mail via the exported SBATCH_MAIL_*).

Nothing here touches `~/bias-test-llms` or `~/bias-test-b200` except `git fetch` and `git worktree add` in
`~/bias-test-llms`, which write only git metadata, not the checked-out files D3's jobs read. If `~/bias-test-d2` already
exists, replace the prep line by `cd ~/bias-test-d2 && git pull --ff-only && mkdir -p logs/d2` (only while no D2 job runs).

Hub env: the same `BF_HUB_ENV=$HOME/envs/bf-hub` works for the new checkout. Its editable `belief_feed` points at another
checkout, so `d2_main.sh` puts `~/bias-test-d2/environments/belief_feed` first on PYTHONPATH and aborts if `belief_feed`
resolves elsewhere; the dry run prints the resolved path. The B200 vLLM env only serves the model and never imports
`belief_feed`, so it needs no change. Stack: arc_eval.sh logs `stack: vllm=... torch=... transformers=... gpu=...` and runs
D3's sm_100 guard; d2_main.sh logs `d2 stack: ...` and writes the same string to `d2_meta.json` and to the contrast JSON's
`meta.stack`.

(a) Prep, then the dry run (CPU, 0 API sessions, ~10 min; outputs only in `$HOME/tmp/d2dry-<jobid>`):
```
cd ~/bias-test-llms && git fetch origin d2-persona && git worktree add -B d2-persona ~/bias-test-d2 origin/d2-persona && cd ~/bias-test-d2 && git log -1 --oneline && mkdir -p logs/d2
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=4 --mem=8G --time=00:30:00 --export=ALL --output=logs/d2/bf-stub-dry-%j.log --wrap='bash environments/belief_feed/scripts/d2_dryrun.sh'
```
Pass = the log shows `job a ok`, `job b ok`, `guard ok`, and `belief_feed=/home/.../bias-test-d2/environments/belief_feed/...`.

(b) After the dry run passes; both can run now, alongside D3:
```
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d2/bf-qwen25-m1-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct N=240 OUT=outputs/arc/d2/qwen25/m1 RESULTS=gates/results/d2/qwen25/m1 bash environments/belief_feed/scripts/d2_main.sh'
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=08:00:00 --export=ALL --output=logs/d2/bf-deepseek-m1-%j.log --wrap='MODE=api SERVED=DeepSeek-V4.1-Flash CONC=3 OUT=outputs/arc/d2/deepseek/m1 RESULTS=gates/results/d2/deepseek/m1 bash environments/belief_feed/scripts/d2_main.sh'
```
- Qwen: 1 B200, 0 API sessions (own vLLM server, CONC 8). 240 episodes; ~50 s agent time per episode on the A100 at
  CONC 8 gives ~25 min plus model load; same 01:30 limit D3 uses for 152 episodes. Outputs
  `outputs/arc/d2/qwen25/m1/train_d2/belief-feed--qwen2.5-7b-instruct--belief-feed--<id>/` and
  `gates/results/d2/qwen25/m1/{baseline_qwen2.5-7b-instruct_train_d2.json, contrast_qwen2.5-7b-instruct.json}`.
- DeepSeek: 3 API sessions (D3 is not using DeepSeek). 160 episodes, ~3-3.5 h at 225 s/episode. Outputs under
  `outputs/arc/d2/deepseek/m1/` and `gates/results/d2/deepseek/m1/`.

(c) Only after D3's gpt-oss jobs have ended (D3 uses up to 6 of the 10 sessions):
```
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=03:00:00 --export=ALL --output=logs/d2/bf-gptoss-m1-%j.log --wrap='MODE=api SERVED=gpt-oss-120b CONC=3 OUT=outputs/arc/d2/gptoss/m1 RESULTS=gates/results/d2/gptoss/m1 bash environments/belief_feed/scripts/d2_main.sh'
```
- 3 API sessions, 160 episodes, ~1-1.5 h. Outputs under `outputs/arc/d2/gptoss/m1/` and `gates/results/d2/gptoss/m1/`.

(d) Once, after every D2 job in `~/bias-test-d2` has ended:
```
cd ~/bias-test-d2 && git add -f logs/d2 environments/belief_feed/outputs/arc/d2 environments/belief_feed/gates/results/d2 && git commit -m "d2-main: qwen25 240 (B200, vLLM 0.11.0), deepseek 160, gptoss 160" && git pull --rebase && git push
```

Not verified here (no ARC access): `git worktree add` on ARC; d2_main.sh in vLLM mode on a B200 (only API mode was run,
against the stub); the owl_b200_normal_short and normal_q time limits; the served ids (`gpt-oss-120b`, `DeepSeek-V4.1-Flash`)
on today's API listing; whether `logs/` is ignored on ARC (the push line uses `-f` either way).

### 5.8 Consolidated commands: 3 sbatch jobs, 3 slurm logs (MULTI_AGENT "Consolidate runs")

Same design as 5.7 (prereg Addendum 1: Qwen-7B N=240 on B200 / vLLM 0.11.0; DeepSeek-V4.1-Flash and gpt-oss-120b N=160 each;
seeds from 2000; worktree `~/bias-test-d2`; hub env and stack notes as in 5.7). What changes: the two API models run in ONE job,
one after the other, through `scripts/d2_api_blocks.sh`. Each block is a full `d2_main.sh` run with its own OUT, RESULTS, TAG=d2
and run record (`d2_meta.json`, `contrast_<served>.json`).

- Only one block runs at a time, so the API job holds at most **3 sessions** (CONC=3), first on DeepSeek, then on gpt-oss.
- Before starting, the wrapper checks every block's folders and refuses to start if any is already used.
- On the first failing block it prints `BLOCK FAILED: <name>`, lists the completed blocks, and stops: later blocks do not start,
  and no folder is deleted or moved. A block cut off by the slurm time limit ends the job without that line, so the last
  `########## block ... start` line tells which block was running.
- Rerun a failed block alone with fresh folders: `BLOCKS="gptoss=gpt-oss-120b" RUN=m2` (see the rerun line below).
- Local stub test (scratchpad, 3 blocks, N=10): block b made to fail. The log named it, block a's folders were complete,
  and c did not start. Rerunning `a` with the same RUN was refused. Rerunning b and c alone with RUN=m2 completed into
  fresh folders, and the failed block's m1 folders were left untouched.
- Timing: DeepSeek ~3-3.5 h (225 s/episode at CONC 3), then gpt-oss ~1-1.5 h, so about 4.5-5 h of work. The limit is
  **07:00:00**.
- gpt-oss starts only after DeepSeek ends, about 3-3.5 h after the job starts. D3's gpt-oss work (two waves of ~1.5-2.5 h)
  should have ended by then, but that depends on when this job starts. If one D3 gpt-oss job is still running, the total
  is 3 + 3 = 6 sessions, within the limit of 10. Two D3 jobs plus this one make 9, which is still under 10, and the config
  retries 429s (max_retries 100). Safest: submit the API job once D3's first gpt-oss wave has ended.

Code: commit **c63da65** or later on d2-persona.

(1) Prep (once, login node; `git fetch` and `git worktree add` write only git metadata in `~/bias-test-llms`; nothing touches
`~/bias-test-b200`). If `~/bias-test-d2` already exists, use `cd ~/bias-test-d2 && git pull --ff-only && mkdir -p logs/d2` instead:
```
cd ~/bias-test-llms && git fetch origin d2-persona && git worktree add -B d2-persona ~/bias-test-d2 origin/d2-persona && cd ~/bias-test-d2 && git log -1 --oneline && mkdir -p logs/d2
```
(2) Dry run, log 1 of 3 (CPU, 0 API sessions, ~10 min, outputs only in `$HOME/tmp/d2dry-<jobid>`; pass = `job a ok`, `job b ok`,
`guard ok`, belief_feed under `~/bias-test-d2`):
```
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=4 --mem=8G --time=00:30:00 --export=ALL --output=logs/d2/bf-d2-dryrun-%j.log --wrap='bash environments/belief_feed/scripts/d2_dryrun.sh'
```
(3) Qwen B200, log 2 of 3 (after the dry run passes; 1 B200, 0 API sessions; 240 episodes, ~25-40 min plus model load):
```
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 HF_HOME=$HOME/hf_cache && sbatch --account=ece-6524-spring2026 --partition=b200_normal_q --qos=owl_b200_normal_short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --export=ALL --output=logs/d2/bf-d2-qwen25-%j.log --wrap='BF_VLLM_ENV=$BF_VLLM_ENV_B200 MODE=vllm MODEL=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-instruct N=240 OUT=outputs/arc/d2/qwen25/m1 RESULTS=gates/results/d2/qwen25/m1 bash environments/belief_feed/scripts/d2_main.sh'
```
(4) API job, log 3 of 3 (after the dry run passes; max 3 sessions; DeepSeek 160 then gpt-oss 160; 07:00 limit):
```
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=07:00:00 --export=ALL --output=logs/d2/bf-d2-api-%j.log --wrap='BLOCKS="deepseek=DeepSeek-V4.1-Flash gptoss=gpt-oss-120b" RUN=m1 CONC=3 bash environments/belief_feed/scripts/d2_api_blocks.sh'
```
Outputs: `environments/belief_feed/outputs/arc/d2/{qwen25,deepseek,gptoss}/m1/train_d2/belief-feed--<served>--belief-feed--<id>/`
(traces, `d2_meta.json`, `contrast.txt`) and `environments/belief_feed/gates/results/d2/{qwen25,deepseek,gptoss}/m1/`
(`baseline_<served>_train_d2.json`, `contrast_<served>.json`).

Only if a block fails (not part of the plan; reuses the same log naming, new folders m2): rerun just that block, e.g.
`cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=03:00:00 --export=ALL --output=logs/d2/bf-d2-api-%j.log --wrap='BLOCKS="gptoss=gpt-oss-120b" RUN=m2 CONC=3 bash environments/belief_feed/scripts/d2_api_blocks.sh'`

(5) Push once, after all D2 jobs have ended:
```
cd ~/bias-test-d2 && git add -f logs/d2 environments/belief_feed/outputs/arc/d2 environments/belief_feed/gates/results/d2 && git commit -m "d2-main: qwen25 240 (B200, vLLM 0.11.0), deepseek 160, gptoss 160" && git pull --rebase && git push
```
Not verified here (no ARC access): the worktree add on ARC, d2_main.sh in vLLM mode on a B200, QoS/partition time limits,
the API ids on today's listing.

### 5.9 DeepSeek yield extension (prereg Addendum 1.4), run m2, 2026-12-23

m1 (9ae8a540) has 55 updating episodes, below the floor of 80. Extension: seeds 2019-2026 x 10 personas = 80 episodes, same
settings as m1 (CONC=3, max_tokens 8000), new folders `deepseek/m2`. No code or config change: `N=80 SEED_START=2019`.
Tested locally with the stub through the same wrapper: 80 episodes, seeds exactly 2019-2026, each persona once per seed, no overlap
with m1, task data identical to the matching Qwen m1 cells, agent config identical to m1 except the stub URL. Submit only after the
analyst's extension addendum is pushed. Expected time about 65 min (m1: 160 episodes in 2 h 10); limit 03:00:00.
```
cd ~/bias-test-d2 && git pull --ff-only && git log -1 --oneline && mkdir -p logs/d2
cd ~/bias-test-d2 && export BF_HUB_ENV=$HOME/envs/bf-hub && sbatch --account=ece-6524-spring2026 --partition=normal_q --cpus-per-task=8 --mem=16G --time=03:00:00 --export=ALL --output=logs/d2/bf-d2-deepseek-m2-%j.log --wrap='BLOCKS="deepseek=DeepSeek-V4.1-Flash" RUN=m2 N=80 SEED_START=2019 CONC=3 bash environments/belief_feed/scripts/d2_api_blocks.sh'
cd ~/bias-test-d2 && git add -f logs/d2 environments/belief_feed/outputs/arc/d2/deepseek/m2 environments/belief_feed/gates/results/d2/deepseek/m2 && git commit -m "d2-main-deepseek-ext: seeds 2019-2026 (80), m2" && git pull --rebase && git push
```

### 5.10 Pooling DeepSeek m1 + m2 (prereg Addendum 3.5), local, after the m2 push

Written before any m2 data existed. Run locally from `environments/belief_feed` after pulling m2: `uv run python analysis/d2_pooled.py`.
Writes `gates/results/d2/deepseek/pooled_m1_m2.json` and pooled traces under `outputs/pooled/d2/deepseek/m1_m2/` (gitignored, for the S1 and
grid script). `gates/gate_e_contrast.py` and everything else the ARC job runs is unchanged.
