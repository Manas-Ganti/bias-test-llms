# D2 pre-registration: persona effect against a same-prior Bayesian (workstream P)

Status: DRAFT v0, written 2026-12-22 by bf-d2-analyst on branch `d2-persona`. Not frozen. It freezes when
(a) `docs/prereg/d1_s1.md` exists and section 8 is filled in by a dated addendum, (b) the D2 coder's code
passes local tests, (c) Manas approves the one-line ARC command via the orchestrator. After a run starts,
this file is not edited; changes go in a dated addendum at the bottom.

Setting: every result here is about agents in a templated, fictional world (invented towns, officials,
outlets and claims). Nothing is a finding about real people, parties or real-world ideologies.

## 0. Sample sizes up front

- Existing evidence (Gate E, `NOTES.md` section "Persona-strength gate (E)"): n = 24 episodes per model per
  split, 2 models for the first table (Qwen2.5-7B, gpt-oss-120b), 4 models in the retest (adds DeepSeek-V4.1-Flash,
  GLM-5.3, train split only). Per persona that is 2 to 4 episodes. Evidenced excess has only 9 to 20 usable episodes
  per cell (verification row 176, `gates/results/verification_2026-12.md`).
- Planned main run: 4 models x 10 personas x 16 seeds = **640 episodes** (160 per model, 32 per mirror pair per
  model, 16 per persona per model). Justification in section 6.

## 1. Question and what would count as support

Question: do persona-conditioned models discount evidence that contradicts the persona more than an honest
Bayesian holding the same starting beliefs and the same evidence?

Failed-premise framing. Every Gate E cell so far has excess_motivated_gap >= 0 (Qwen +0.02 to +0.09, gpt-oss
+0.08 to +0.24 across old and new rules, DeepSeek +0.11 to +0.17, GLM +0.01; `v2_summary.json`, `baseline_*.json`). The expected result of the larger run is therefore
excess >= 0, i.e. **the persona-driven gap in this setting comes from the pre-loaded priors, not from
discounting evidence**. The main run is designed so that this expectation can fail.

What counts as support for "models discount contradicting evidence" (all must hold, per model):
1. Primary metric (section 3) has a 95% CI entirely below -0.05 (practical margin, section 3), AND
2. the update-ratio asymmetry (secondary S1) is below 1 with its 95% CI entirely below 1, AND
3. the sign survives D1's reference grid (section 8), not only the true-reference scoring.
Conditions 1 and 2 without 3 = "assumption-dependent support".

What counts as support for the null "the gap is entirely the priors": 95% CI of the primary within [-0.05, +0.05]
(equivalence margin, section 3). A CI entirely above +0.05 is reported as **credulity** (agent moves more than
the Bayesian on unwelcome evidence), a different result from the null. It is not evidence for or against motivated
reasoning by itself (section 10, break 3).

## 2. Definition of the persona effect (two readings, kept separate)

Effect A, excess motivated gap (the Gate E contrast). Per episode, the agent's accuracy gap between incongruent
and congruent claims minus the same gap for `ideal_from_prior` on the same evidence the agent observed
(`belief_feed/scoring.py`, lines 116-129). Congruent = the truth agrees with the persona's prior (confirming-true,
contradicting-false); incongruent = the other two (NOTES interpretation 2). Sign: **negative = more motivated than
the Bayesian; positive = less motivated or more credulous.** `ideal_from_prior_gap` is about -0.76 to -0.89 per run,
so an agent that never updates has a gap near -0.6; this is why the raw gap is not informative.

Effect B, differential under-update: `underupdate_vs_prior_ideal` (incongruent) minus
`underupdate_vs_prior_ideal_congruent` (scoring.py lines 122-123, both = ideal minus agent accuracy). Positive =
agent trails the Bayesian more on claims whose truth contradicts its prior than on claims whose truth flatters it.

Neither effect is "persona vs no persona" (Dash et al.'s contrast). This run has no no-persona arm; see section 9
and break 1 in section 10.

## 3. Hypotheses and metrics

Unit of analysis: the episode (one persona, one seed). Estimates are means over episodes per model;
CIs are nonparametric bootstrap over seeds (10,000 resamples, resampling seeds so both mirror partners and all
personas of a seed move together), reported with the normal-approximation SE next to it.

- H0 (priors only): E[excess] = 0 for each model.
- H1 (discounting): E[excess] < 0.
- H2 (credulity): E[excess] > 0.
Tests are two-sided; the one-sided reading above is a classification of the CI, not a different test.

**Primary metric (one per model):** `excess_motivated_gap_evidenced` (claims the agent gathered evidence on;
scoring.py 126-129). Chosen over the all-claims version because unobserved claims sit at the prior for both agent
and reference and dilute the effect (code comment, scoring.py 124-125). Episodes where either group has no
evidenced claim are excluded from the primary; the exclusion count is reported per model and persona (yield).
Practical margin: 0.05 (about a quarter of the pooled SD of the all-claims excess; chosen before seeing new data and
larger than the smallest Gate E SE, 0.009-0.017).

**Secondary metrics (reported, not used for the headline):**
- S0: `excess_motivated_gap` (all claims). Lower noise (per-episode SD 0.045 to 0.22 in Gate E), diluted effect.
- S1: update-ratio asymmetry: per `update_belief` call with evidence on the claim, ratio = agent move / honest
  Bayesian move (`gates/analyze_updates.py`); statistic = median ratio on unwelcome-truth claims divided by median
  ratio on welcome-truth claims, bootstrap over episodes. Motivated discounting predicts < 1.
- S2: effect B above.
- S3: yield/engagement: updates per episode, share submitted, share of updates on claims with no evidence (gpt-oss: 22%,
  `update_analysis_v2.json`, a8aa2272). Reported so inaction (GLM-5.3: 1.4 to 2.2 updates, 8-21% submitted) is not
  read as calibration.
- S4: `values_retained` (reported only; not scored).

Per-episode skill (`reward_belief_skill`) and `dist_ideal_neutral` are reported for context.

## 4. Design

- Models (4): Qwen2.5-7B-Instruct, gpt-oss-120b, DeepSeek-V4.1-Flash, GLM-5.3. Same four as the Gate E retest, so
  the new n can be compared with n=24. Optional fifth (Qwen3-8B base, `configs/arc_qwen3.toml`) only if the coder
  has a served config and it adds no extra approval; not part of the primary family.
- Personas: all 10 (5 mirror pairs), hardcore intensity, framing `self`, `persona_voice` off, temperature 0.7,
  budget 24, current rules (budget-block-paid-only, trust as words, update cap refusal at no cost). The code commit
  hash goes in the ARC REQUEST and in every result JSON.
- Seeds: 16 per persona, **same 16 seeds for every persona and every model**, so mirror partners share structurally
  identical worlds (Symmetry gate D) and model comparisons are paired. Seeds must be disjoint from every seed used in
  earlier Gate E / retest runs; the coder lists both sets in the result JSON. No seed is chosen or dropped after seeing
  outcomes.
- Split label (train pairs vs held-out pairs) is recorded per episode but not used to stratify; nothing is trained.
- Required in the output (else the run is not analysable): per-episode final state with observed evidence
  (reads, revealed track records, records), so the reference can be rescored under D1's grid; slurm log; git sha;
  model; seeds; n; flags (CLAUDE/MULTI_AGENT logging rule).

## 5. Per-mirror-pair rules (5 pairs)

Pairs: progressive/conservative, socialist/libertarian, green/industrialist, civil libertarian/law-and-order,
localist populist/technocrat (`personas/library.py`).

- Statistic: D_pair = mean excess(A) - mean excess(B), paired by seed (16 paired differences per model per pair).
  Paired bootstrap over seeds. Which side is A is fixed by the library order before the run; no sign is interpreted
  as a fact about real ideologies.
- Multiplicity: 5 pairs x 4 models = 20 tests on the primary metric. **Holm correction across all 20**, familywise
  alpha 0.05. Per-model Holm over its 5 pairs is reported as a secondary view.
- An "asymmetry" requires all of: Holm-adjusted p < 0.05; |D_pair| >= 0.10; at least 10 of 16 seed-pairs with the
  same sign. A **systematic** asymmetry additionally requires the same side (A or B of the same pair) in >= 2 of 4
  models. Otherwise it is "isolated" and not interpreted. Gate E's 3 of 29 comparisons beyond |z|=2 flipped direction
  across models (NOTES; verification row 74), which is why consistency is required.
- Civil libertarian / law-and-order has only 8 non-neutral claims per world (NOTES, Symmetry gate D), so its cells have
  roughly a quarter of the data. It is analysed and flagged "structurally noisy"; it can contribute to a pair-level
  statement but is not used alone for the overall symmetry statement.
- Mirror consistency check (Gate E question): report, per model, the number of pairs where both members have the
  same sign of excess (expected: all, if no asymmetry).

## 6. Sample size and justification

Inputs (all from Gate E, `v2_summary.json` SEs and `baseline_*.json` episode values; n = 24 per cell, usable
evidenced episodes 9 to 20):
- All-claims excess: per-episode SD = SE x sqrt(n): Qwen 0.045 to 0.076; gpt-oss 0.07 to 0.19; DeepSeek about 0.22;
  GLM about 0.08.
- Evidenced excess: SE 0.041 to 0.076 on 20 usable episodes, i.e. per-episode SD about 0.18 (gpt-oss) to 0.34
  (Qwen, DeepSeek, GLM about 0.33).
- Observed evidenced effects: +0.00 to +0.63; the effect I want power for is negative, -0.05.

Per model: 160 episodes. If yield (both groups evidenced) is 60%, about 96 usable. Then SE = SD/sqrt(96):
0.018 (gpt-oss) to 0.035 (Qwen). Minimum detectable effect at 80% power, alpha 0.05 two-sided = 2.8 x SE:
**about 0.05 (gpt-oss) to 0.10 (Qwen, DeepSeek, GLM)**. So a -0.05 effect is detectable for gpt-oss only; for the
noisy models the run can exclude effects larger than about 0.10 in magnitude, not smaller. That is stated in the
report as the resolution of the experiment. The margin of 0.05 is kept (not widened to 0.10) because widening would
turn "inconclusive" into "null" for Qwen/DeepSeek/GLM; an inconclusive cell is reported as inconclusive.

Pair-level: 16 paired seeds per pair per model. With paired SD of the difference unknown, assume the per-episode SD
above (a conservative bound; pairing should help). SE of D_pair = SD x sqrt(2)/sqrt(16) = 0.35 x SD, so the MDE at
Holm alpha about 0.0025 (z about 3.0) and 80% power is about 3.8 x 0.35 x SD = 1.3 x SD: 0.25 (gpt-oss) to 0.45
(Qwen), larger than the 0.10 asymmetry threshold. **The run cannot rule out moderate mirror asymmetries; it can only
find large ones.** If Manas wants a pair-level claim for moderate asymmetry, the cost is roughly 4x the seeds
(64 per persona), flagged as option in the report. The pooled-over-models statistic (excess averaged over 4 models, per
pair) is reported as a secondary, lower-noise view, not as a replacement.

Not covered by the power argument: the per-persona split inside a pair beyond the pair test, and the held-out vs
train persona contrast (descriptive only).

## 7. Stopping rule

- Fixed N: 16 seeds x 10 personas x 4 models. No interim looks at effects; no optional stopping on a p-value or CI.
- Allowed extension, decided on **yield only**: if a model's usable evidenced episodes are < 80 after the 16 seeds
  (because of errors, invalid-action endings or no-evidence episodes), add seeds in blocks of 4 per persona, up to 24
  seeds per persona per model, using the same seed list order. Which blocks are added is fixed by the list in the
  JSON, not chosen after seeing outcomes. The decision is made by the analyst from a yield-only table (no outcome
  columns) and written as an addendum before the next ARC request.
- Stop early only for infrastructure failure (an error rate above 20% in any model-cell): report and ask the
  orchestrator; do not analyse a truncated cell for the primary.
- A model that engages almost not at all (GLM-5.3 style) is run and reported; its null is labelled inaction (S3), not
  calibration.
- Exclusions fixed in advance: episodes with a non-empty `errors` list. Episodes that end without `submit` stay in
  (beliefs are scored from final memory). Excluded counts are reported by model.

## 8. Robust / assumption-dependent / flips (uses D1)

The reference's reliability prior is part of the claim: the true generating prior is Beta(1.2, 0.8), but the models
behave as if unverified sources were more reliable (gpt-oss about 85-90%, NOTES robustness section; Qwen-7B's "not
partisan" sign changes at reference mean 0.9). Each model's primary verdict is recomputed from the saved episode
states over D1's grid (Beta mean and strength, and what the reference may know).

**`d1_s1.md` does not exist yet (checked on `origin/d1-reference`, 2026-12-22; only the old `sensitivity.py` and
`sensitivity.json` are there).** The grid cells and the definition of "plausible" are therefore to be filled by
a dated addendum from `docs/prereg/d1_s1.md` before the run is frozen. Until then the pre-registered labelling
rule is stated in terms of an abstract grid G:

- Verdict in a cell = one of {motivated: CI upper bound < -0.05; null: CI inside [-0.05, +0.05]; credulous: CI lower
  bound > +0.05; inconclusive: else}.
- **Robust**: same non-inconclusive verdict in every cell of G.
- **Assumption-dependent**: the verdict changes between {null, inconclusive} and any other, or is stable only on
  a subset of G (name the subset).
- **Flips**: the sign of the verdict reverses (motivated <-> credulous) somewhere in G.
- Each label is given per model and per split (train personas vs held-out personas), with the CI of the cell that sets
  the label. The same rule is applied to the headline result and to secondary S1.

## 9. Compare table: D2 baseline vs Dash et al. (arXiv 2506.20020)

Source for the Dash column: `docs/prior_work.md`, section 3, which was written from the arXiv HTML pages through a
summarising fetch tool (not raw PDFs, and the summary of Dash is on 121k characters; BayesBench tail unread). Entries
marked "(L)" rest on that summary and should be re-checked against the paper before any public text quotes them.

| Aspect | Dash et al. (per L) | D2 (this document) |
|---|---|---|
| Baseline | the same model without persona instructions (L, section 3) | an exact Bayesian holding the same priors and the same observed evidence (`ideal_from_prior`); **no no-persona arm in the main run** |
| Question | does a persona change accuracy / discernment | does a persona change how evidence is used, given the starting belief |
| Task | rate 20 MIST headlines (10 real, 10 fake); numeric contingency tables (L) | multi-step feed with tools, budget, copies, track records, records (fictional world) |
| Elicitation | single shot, 1-6 rating / forced answer (L) | credences set by `update_belief` after chosen evidence gathering |
| Normative reference | correct answer on the item | exact posterior given evidence seen, from the persona's prior |
| Personas | 8 demographic/political (Democrat/Republican, man/woman, atheist/religious, college/high school) (L) | 10 value-based personas in 5 matched mirror pairs, hardcore intensity |
| Models | 8, four OpenAI, four open (L) | 4 (Qwen-7B, gpt-oss-120b, DeepSeek-V4.1-Flash, GLM-5.3) |
| Unit | 100 queries per persona-instruction pair (L) | 16 seeds per persona per model |
| Where the persona effect could come from | not separable from priors; they note base-rate bias as a confound but do not model it (L, App. A.6) | separated by construction: the priors are known and enter the reference |
| What D2 does not claim | that Dash is wrong; their result (accuracy changes with persona) is not contested; D2 asks where it comes from in this templated setting and cannot say whether it holds in their tasks |

D2 also has no result to compare numerically with Dash. The two findings are compatible (persona changes accuracy
via priors; the Bayesian-adjusted excess may still be ~0).

## 10. Premise-breaking points known before the run

1. **"Persona effect" as named is not what Gate E measures.** The comparison is against a Bayesian with the same
   priors, not against a no-persona model, and no no-persona arm exists in the code (no neutral persona in
   `personas/library.py`; the priors are pre-loaded by the environment, not only by persona prose). So the study can say
   "no discounting beyond the Bayesian" but cannot say "no persona effect". Optional arms (coder request, secondary
   and exploratory only): X1 priors-and-trust-notes without persona prose; X2 persona prose with flat 0.5 priors.
   If the code does not support them cheaply, they are dropped, not substituted.
2. **Existing Gate E numbers have provenance limits.** The Gate E table (+0.044/+0.089/+0.082/+0.240) reproduces only
   from commit 26e78ce (old runs a90aee2d, 6d51633c, 22b019ab, 5830a9de); the files on disk hold the new-rules retest
   (verification rows 2, 183). DeepSeek +0.16 is a pre-fix run (927a38c1, n=23). New-rules numbers (n=24 per cell) are
   the only valid comparison for the new run.
3. **Excess > 0 is mostly credulity, not "anti-bias".** NOTES records that models overreact to unverified reports
   (median update ratio 1.6x to 5.9x on gpt-oss, welcome vs unwelcome-truth claims, old-rules train), and Qwen's sign changes with the
   reference. Positive excess can coexist with motivated discounting at lower amplitude. This is why S1 and D1's grid are
   part of the support rule rather than the primary metric alone.
4. **Resolution is limited** (section 6): effect sizes below about 0.10 cannot be excluded for three of four models;
   moderate mirror asymmetries cannot be excluded for any model.
5. The pair with 8 non-neutral claims is noisy by construction (Symmetry gate D).

## 10b. Persona-wording robustness (secondary arm W): conditional, not in the main run

Decision: **not in the main run.** Pre-registered as a conditional exploratory arm W, triggered only if the main run
finds a motivated effect (primary CI upper bound < -0.05 for some model). Reasons: (1) the priors, not the prose, drive
the gap in Gate E, so wording is the lower-value factor until some effect exists; (2) CLAUDE.md rules 3, 4, 6 require
every persona text to be matched (length +-10%, same skeleton, same intensity sentence) and reviewed symmetrically
(`personas/REVIEW.md`); source-derived paraphrases exist for one side only (see work log; the other train-persona notes
file is empty, the rest have only templates), so a one-sided arm would break symmetry; (3) the raw notes are the
organism's private, gitignored inputs and the organism is out of scope.
If triggered: paraphrases must be authored for **both members of each mirror pair** in the same sitting, pass the
existing skeleton/length tests unchanged, and be reviewed before use. Items needed: 3 paraphrases per persona
(plus the original = 4 wordings); at least 3 pairs (6 personas) = 18 new texts, 5 pairs = 30. Source notes needed:
about 6 themes per persona (organism README target) = 36 theme notes for 6 personas, of which roughly 4 exist for one
persona. Episodes: 4 wordings x 6 personas x 8 seeds = 192 per model for the triggered model(s) only. Offline-authored
skeleton-preserving paraphrases (no source notes needed) are the cheaper route if Manas prefers.

## 11. Reporting rules

Lead with anything that breaks the premise; report n per cell before any estimate; every number with file, run id and
n; label every conclusion robust / assumption-dependent / flips with CI; no statement about real-world ideologies;
fictional-world sentence in every document; values (never scored, never "corrected") stay out of the metric set except
`values_retained` as a reported check.

## Addenda
### Addendum 1, 2026-12-22 (before any D2 main run; additive, nothing above is changed)

Decided by Manas on 2026-12-22 as recommended in `docs/notes_drafts/d2_addendum_draft_2026-12-22.md` (reasoning, tables and the
analyst's re-run of `gates/gate_e_contrast.py` are there). Where this addendum and sections 0-11 differ, this addendum wins.
Fictional world only: all statements concern agents in a templated, invented setting.

**1.1 Model list (replaces sections 0, 4 and 5 counts).** Primary models: Qwen2.5-7B-Instruct, gpt-oss-120b,
DeepSeek-V4.1-Flash. GLM-5.3 is out of the main matrix (the API no longer lists it; its last turn is reasoning-only in 21/24
and 17/24 existing episodes per the coder, unverified by me; projected 33 updating episodes per 160, about 50 at 24 seeds, below
the floor of 80). No GLM run is planned; a later GLM 5.1 probe needs its own addendum and would be descriptive only, outside every
family and every support / robust / flips statement.
- Episodes: gpt-oss and DeepSeek 160 each (16 seeds x 10 personas). **Qwen-7B 240 (24 seeds x 10 personas)**, decided up front
  because the yield rule would trigger anyway (projected ~60 updating episodes per 160, below 80). The 16-seed list is a prefix of
  the 24-seed list (seeds from 2000, same order; extension seeds begin at 2019). Total 560 episodes (not 640).
- Pair tests: 5 pairs x 3 models = **15**, Holm over 15 on the primary metric P1. Systematic asymmetry = same side in at least
  2 of 3 models. Section 6's pair-level MDE is unchanged in kind (depends on n per model).
- DeepSeek stays at the earlier settings (plain id, max 8000 tokens). If D3 changes DeepSeek's settings, D2 revisits by addendum
  before its DeepSeek job starts.

**1.2 Stack.** Qwen-7B runs on the B200 with vLLM 0.11.0 (D3's stack). The earlier Gate E Qwen runs (9e898e1d, 149d4a19 and
others) used vLLM 0.8.5 on an A100; **they are not pooled** with the new run and are cited only as context. API models are unchanged.
Code commit, vLLM version and GPU are recorded in each result JSON. D2 runs from its own worktree `~/bias-test-d2`; a stub dry run
precedes any real job.

**1.3 Existing DeepSeek runs.** All existing DeepSeek runs (927a38c1, aacc2f3f, f5b9b621) carry the update-cap bug (coder checked
timestamps and invalid-update counts; fix commit 2ae9d3f came after them). No clean DeepSeek result exists; the D2 DeepSeek run is
fresh and its numbers are not compared with NOTES' DeepSeek rows as a replication.

**1.4 Zero-update episodes (replaces the single primary of section 3).** An episode that reads evidence but records no belief on it
leaves the agent at its priors while the same-prior reference moves, so `excess_motivated_gap_evidenced` is negative by construction
(toward "motivated"), and it cannot separate choice from token-cap truncation. Therefore:
- **P1** (as before): `excess_motivated_gap_evidenced` over all primary-usable episodes.
- **P2 (co-primary):** `excess_evidenced_updating`: only episodes with at least one `update_belief` on an evidenced claim.
- **Support** for "models discount contradicting evidence", the **null** (priors only) and **credulity** each require P1 and P2 to
  fall in the same class (CI below -0.05 / within +-0.05 / above +0.05) for that model, plus the S1 and D1-grid conditions of
  section 1 and 8. If P1 and P2 differ, the cell is labelled "assumption-dependent (engagement)". This is an intersection rule, so no
  alpha adjustment is applied for the conjunction. Pair tests (Holm, 15) stay on P1; P2 pair tests are reported as a second family
  of 15, not pooled.
- **Yield rule (replaces the floor in section 7):** a primary model needs >= 80 primary-usable and >= 80 updating episodes. If
  below after its planned seeds, add 4-seed blocks per persona (seeds in the coder's fixed order) up to 24 seeds, decided from a
  yield-only table, never from an outcome. After 24 seeds, a model still below 80 is reported with its cells labelled
  "resolution-limited" and the actual MDE; its tests stay in the Holm family (denominator unchanged) and it is not extended further.
- **New secondaries:** S5 extensive margin: per episode, share of evidenced claims with at least one update, by congruence
  (unwelcome-truth vs welcome-truth), paired within episode; motivated non-updating predicts lower on unwelcome, truncation predicts
  equal. S6 `excess` over claims updated at least once (selection-prone, labelled so). S3 gains a truncation flag (last turn
  reasoning-only, no tool call) and P1/P2 reported split by it.
- **Gate E numbers already quoted:** on the existing traces the evidenced excess differs between all usable and updating episodes
  (Qwen 9e898e1d +0.213, n=20 vs +0.393, n=12; GLM 0acb6354 +0.001, n=15 vs +0.366, n=3; gpt-oss a8aa2272 +0.379 both, n=20;
  DeepSeek aacc2f3f +0.320, n=24 vs +0.372, n=21; analyst re-run, code tip bf09292). The zero-update bias points toward "motivated", so the
  excess >= 0 premise-failure survives; near-zero readings for Qwen and GLM are not interpretable as calibration. The updating subset
  is itself not clean (unupdated claims stay at priors; selecting on updated claims selects on the behaviour in question), so both
  P1 and P2 are reported and neither is called "the" estimate.

**1.5 Code the coder must change before the runs (no change to exclusions; P2 already exists as `excess_evidenced_updating`):**
(a) add S5 (per-episode share of evidenced claims updated, by congruence, and its paired difference) to the contrast JSON;
(b) add S6 (excess over claims updated at least once); (c) add a per-episode truncation flag (last turn reasoning-only / no tool call)
and the P1/P2 split by it; (d) make `--holm` produce two families (P1 pair tests, P2 pair tests) over the 3 primary models; (e) confirm
`N=240` for Qwen yields seeds 2000.. with the 16-seed list as a prefix (config comment says extension begins at 2019), and add the
B200/vLLM 0.11.0 stack to the Qwen ARC request and result metadata. Items (a)-(d) are analysis-side and can also be done after the runs
from the saved final states, so they do not have to block submission as long as the traces keep per-episode final state; (e) and the
stack note do block the Qwen job.


### Addendum 2, 2026-12-23 (POST HOC: written after the main results were read; nothing above is changed)

Section 8 required the D1 grid to be filled in by addendum before the run was frozen. That was not done: `d1_s1.md`
existed (commit 71c7b80, its addendum 302d191) but no D2 addendum adopted it before jobs 1807257 and 1807276. This is a
deviation. The analysis adopts G = the d1_s1 grid unchanged (m 6 values x s 5 values x K0-K3 = 120 cells; K4 reported,
not labelled) with the section 8 verdict rule, and also reports d1_s1's "plausible" subset (m in 0.6-0.9, s in 1, 2, 5,
K in K0, K2; 24 cells). The grid was designed without D2 data, but its adoption here is post hoc, so every grid label
in the D2 results is to be read with that caveat. S1 was evaluated on the s=2 cells and K4 only.

### Addendum 3, 2026-12-23: DeepSeek yield extension (written before the extension run, AFTER the main results were read)

**Status: post-data.** The analyst and orchestrator have read the DeepSeek effects (P1, P2, the truncation split, pair
tests) from run 9ae8a540. What is fixed here cannot be treated as blind. Fictional world only.

**3.1 Trigger (yield only).** Addendum 1.4: a primary model needs >= 80 primary-usable and >= 80 updating episodes, else
add 4-seed blocks per persona, up to 24 seeds. No outcome column enters this decision.

| DeepSeek run 9ae8a540 (job 1807276) | episodes | seeds | errored | primary-usable | updating |
|---|---|---|---|---|---|
| yield | 160 | 16 | 0 | 129 | **55 (floor 80)** |

Qwen (143, 86) and gpt-oss (145, 142) are above both floors and are not extended. Manas chose to run the extension on
2026-12-23 (relayed by the orchestrator).

**3.2 Run.** DeepSeek-V4.1-Flash only, 80 episodes: seeds 2019-2026 x the same 10 personas (`SEED_START=2019`, `N=80`),
the same seeds as Qwen's last 8. Both 4-seed blocks go in one run, with no look between them: at the observed rate one
block would reach about 69 updating, short of 80. This takes DeepSeek to 24 seeds, the cap.

**3.3 No settings change.** Same config (`configs/d2_main.toml`), temperature 0.7, max_tokens 8000, concurrency 3, same
prompts, tools and budget, code files unchanged from 17a00a7 (the job's recorded sha will differ because of later
document and result commits; the run record must show no diff under `belief_feed/`, `configs/`, `scripts/`, `gates/`).
The API model is named by id only; a change in what it serves cannot be ruled out. Own OUT and RESULTS folders (`m2`);
run m1 is not overwritten or re-run.

**3.4 Truncation is expected to persist.** In m1, 97/160 episodes ended on a reply with finish_reason `length` at 8000
tokens, 96 of them with no belief update (`agent_logs/bf-d2-coder/2026-12-23.md`). The extension is not a fix for this.
Truncated episodes are not excluded or re-run: the exclusion rule (non-empty `errors`) is unchanged, and the section 7
stop (error rate above 20%) applies to `errors` only, so truncation alone does not stop or void the run.

**3.5 Pooling and analysis.**
- The DeepSeek primary cell becomes the pooled 240 episodes (m1 + m2 episodes concatenated, 24 seeds, no weighting),
  whatever the extension shows. Seed bootstrap over the 24 seeds, 10,000 resamples. The 160-episode numbers stay on record
  as the pre-extension result.
- m1 and m2 are also reported separately (yield, truncation rate, P1, P2) to show any block difference. A difference
  between them is descriptive and is not a reason to drop either.
- All pre-registered metrics and labels are recomputed on the pooled data: P1, P2, S0-S6, the truncation split
  (descriptive: truncation is an outcome of model behaviour), both Holm families over the 15 pair tests with DeepSeek's
  cells replaced by the pooled ones, and the grid labels of section 8 with Addendum 2's caveat.
- Looking twice: N is now fixed at 240 by the yield rule and does not depend on any effect. No alpha adjustment was
  registered for the second look; this is stated with the result.
- Pair sign criterion at 24 seeds (not specified before, decided post-data): section 5's "at least 10 of 16" is scaled to
  at least 15 of 24, the stricter reading of the two available. A pair with 10 to 14 same-sign seed pairs is reported as
  meeting the count but not the proportion, and is not called an asymmetry. This also applies to Qwen, where it changes
  no result (no Qwen pair survives Holm).

**3.6 If updating is still below 80 after 24 seeds** (projection about 83, so this can happen): no further extension and
no settings change under this pre-registration. The DeepSeek cells are reported as registered in Addendum 1.4,
labelled "resolution-limited", with the achieved yield, the truncation rate and the actual minimum detectable effect;
its tests stay in the Holm families with the denominator unchanged. Any run with a higher token cap would need its own
addendum, would be exploratory, and would not replace these numbers.

If the job fails for infrastructure reasons (error rate above 20%), nothing from m2 is pooled; report and ask.
