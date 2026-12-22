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

## 2. Proposed matrix (for the analyst to fix N in the pre-reg)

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
