# DRAFT addenda to docs/prereg/d2_main.md (not frozen; nothing here is a result)

Author: bf-d2-analyst, 2026-12-22. Status: DRAFT for the orchestrator and Manas. `docs/prereg/d2_main.md` is NOT edited.
If approved, the text under "Addendum A" and "Addendum B" is copied into the Addenda section of the pre-reg with a date
before any D2 main run starts. Fictional world only: every statement is about agents in a templated, invented setting.

## What I checked myself (so the numbers below are mine, not only the coder's)

I re-ran `gates/gate_e_contrast.py` (code in the d2-persona worktree, tip bf09292) on the four existing new-rules traces,
`--reps 500`, scratch output only. Source: `environments/belief_feed/outputs/arc/train/belief-feed--<model>--belief-feed--<run id>`.

| model | run id | n episodes | `excess_evidenced` (all usable) | n usable | `excess_evidenced_updating` | n updating | updates/episode |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 9e898e1d (train) | 24 | +0.213 +- 0.076 | 20 | +0.393 +- 0.092 | 12 | 2.96 |
| gpt-oss-120b | a8aa2272 (train) | 23 | +0.379 +- 0.041 | 20 | +0.379 +- 0.041 | 20 | 7.17 |
| DeepSeek-V4.1-Flash | aacc2f3f (train, cap bug) | 24 | +0.320 +- 0.074 | 24 | +0.372 +- 0.078 | 21 | 12.33 |
| GLM-5.3 | 0acb6354 (train) | 24 | +0.001 +- 0.068 | 15 | +0.366 +- 0.218 | 3 | 1.38 |

Yield per model (usable / updating, coder's table, `docs/d2_run_matrix.md` 5.2, projected to 160 episodes; not re-derived
by me beyond the four rows above): Qwen ~97/60, gpt-oss ~136/136, DeepSeek ~157/127, GLM ~110/33.

## Premise-breaking points (first)

1. **Zero-update episodes make `excess_evidenced` negative by construction.** An episode that reads evidence but records no belief
   on it keeps its priors while `ideal_from_prior` moves toward the truth, so the agent's incongruent-minus-congruent gap stays
   at about -0.9 and the reference's gap shrinks. Excess = agent gap minus reference gap, so it goes negative, in the "motivated"
   direction. It cannot tell a model that ignores evidence on purpose from one that was cut off by the token cap.
2. **The earlier Gate E "excess gap" numbers share this bias, unevenly.** The table above shows it: for Qwen the evidenced excess is
   +0.213 on all usable episodes and +0.393 on updating episodes; for GLM-5.3 it is +0.001 and +0.366 (n=3 updating, wide). The
   NOTES statements that GLM "is not partisan" or "barely engages, so ~0 reflects inaction" and the Qwen near-zero evidenced values
   (+0.065 on eval_persona, n=9 usable, `149d4a19`) are therefore not interpretable as calibration. gpt-oss has no zero-update
   episodes in these runs, so its +0.38 / +0.57 are not affected. The all-claims excess (`excess_motivated_gap`) has the same
   bias, diluted by unevidenced claims (my inference from the formula; I did not quantify it).
   **Direction of the damage:** the bias pushes toward "motivated". The failed-premise result (excess >= 0) therefore survives it and
   the true credulity is, if anything, understated for Qwen and GLM. What is lost is the near-zero readings, not the sign.
3. **The updating subset is also not clean.** Within an episode with at least one evidenced update, claims the agent did not
   update still sit at their priors. Restricting to claims the agent updated would remove that, but selects on exactly the
   behaviour motivated discounting would show (not updating unwelcome claims). So no single subset is "the" correct estimate; the
   two estimates bracket the answer and the extensive margin (S5) is reported separately.
4. **No clean DeepSeek result exists.** All existing DeepSeek runs (927a38c1, aacc2f3f, f5b9b621) carry the update-cap bug (coder
   checked timestamps and invalid-update counts; fix commit 2ae9d3f came after). NOTES' "retest" DeepSeek rows and V's row 176 call
   aacc2f3f new-rules; it is not. D2's DeepSeek run is fresh, not a replication.
5. **GLM-5.3 "barely engages" may be truncation** (coder: last turn reasoning-only in 21/24 and 17/24 episodes; not verified by me).

## Addendum A (draft): zero-update episodes and the metric set

Recommendation: **co-primary, with an intersection rule, not a replacement.**
- P1 (unchanged): `excess_motivated_gap_evidenced`, all primary-usable episodes. Answers: do final beliefs trail the same-prior
  Bayesian on unwelcome evidence, whatever the reason (including not updating).
- P2 (new, co-primary): `excess_evidenced_updating`, only episodes with at least one `update_belief` on an evidenced claim.
  Answers: when the agent engages, does it discount unwelcome evidence.
- Support for "models discount contradicting evidence" needs P1 AND P2 CIs entirely below -0.05 (intersection-union: both must
  reject, so no alpha adjustment is needed for the conjunction), plus S1 below 1 and D1's grid as already written. If only P1
  qualifies, it is labelled "truncation- or inaction-sensitive", not support.
- Null (priors only) and credulity labels likewise require both P1 and P2 to land in the same class; if they differ the cell is
  "assumption-dependent (engagement)".
- Holm: the pair family stays on P1, 3 models x 5 pairs = 15 tests (if Addendum B is adopted; 20 with four models). P2 pair
  tests are a second family of the same size, reported alongside, not pooled into P1's family. Pair asymmetry still needs the
  prereg conditions (adjusted p < 0.05, |D| >= 0.10, >= 10 of 16 same-sign seed pairs; systematic = same side in >= 2 models,
  which with 3 models means 2 of 3).
- New secondaries: S5 extensive margin, per episode the share of evidenced claims with at least one update, by congruence
  (unwelcome vs welcome truth), paired within episode; motivated non-updating predicts lower on unwelcome, truncation predicts
  equal. S6 `excess` over claims updated at least once (intensive margin, flagged selection-prone). S3 gains a truncation flag
  (last turn reasoning-only) and P1/P2 split by it. Coder request for S5, S6 and the flag; the contrast JSON has none of them yet.
- Reason for co-primary over replacement: P2 alone conditions on a post-treatment behaviour and drops 40% of Qwen and most of GLM
  episodes; P1 alone cannot separate truncation from choice. Reporting both is cheap (same run) and the conjunction is the
  conservative reading for any claim of motivated discounting.
- What it means for Gate E numbers already quoted: restate every evidenced excess with both columns; do not quote "near zero" for
  Qwen eval_persona or GLM as a finding; cite gpt-oss as unaffected.

## Addendum B (draft): model list

Recommended (Option 1): primary models Qwen2.5-7B-Instruct, gpt-oss-120b, DeepSeek-V4.1-Flash. 3 models, 15 pair tests (Holm over 15).
GLM is exploratory only: no pair tests, no inclusion in any support, robust or flips statement.
- Why: even at the 24-seed cap GLM-5.3 projects to about 50 updating episodes (33 at 16 seeds), below the 80 floor in prereg section 7;
  its engagement is confounded with truncation; the API no longer lists 5.3 (Manas, 2026-12-22: GLM 5.1, gpt-oss, DeepSeek).
- Record in the addendum: the existing DeepSeek runs are all cap-bug runs, so the D2 DeepSeek cell is a fresh run, not a replication.
- Per-model MDE with the lower model count is unchanged (it depends on n per model, not on the family size), but the Holm
  threshold for the smallest pair p is 0.05/15 = 0.0033 instead of 0.0025.

Alternative (Option 2): keep GLM in the family under its new name. Not recommended: a different model (5.1, id from `/models`) than
the pre-registered 5.3, and the yield rule would likely leave it "inconclusive".

Alternative (Option 3), if Manas wants GLM information: an exploratory probe of GLM 5.1, 10 personas x 2 seeds = 20 episodes, same
config, reported as descriptive (counts of updates, truncation endings, P1/P2 with CIs flagged unreliable at n=20, no hypothesis test).
Pre-registered stop: none beyond 20; it is not extended on any outcome.

## Does 160 per model give enough updating episodes? Stopping rule update

No for Qwen. Projected updating episodes at 16 seeds: gpt-oss ~136, DeepSeek ~127 (cap-bug run; the fix may raise it), Qwen ~60,
GLM ~33. The prereg floor is 80 usable; for P2 the floor is 80 updating episodes per model.
- Rule (yield only, as before): after the 16 seeds, if a primary model has < 80 usable (P1) or < 80 updating (P2) episodes, add 4-seed
  blocks per persona up to 24 seeds, seeds from 2019 in the coder's fixed order. Qwen at 24 seeds projects to about 90 updating, so
  it clears the floor in one or two blocks (the coder's d2_main.sh supports `SEED_START`).
- Cheaper alternative: pre-register Qwen at 24 seeds from the start (240 episodes, ~45 min on one A100 per the coder's 50 s/episode),
  which avoids a second ARC round trip. I recommend this (it uses the same decision a yield rule would reach, and the decision is
  not outcome-based).
- If a model is still below 80 after 24 seeds: keep it in the report, label its P2 cells "resolution-limited", state the actual
  MDE (about 2.8 x SE, e.g. SE 0.044 at 60 updating episodes with the planning SD 0.34 gives about 0.12), and do not extend further
  on that model. Its pair tests are reported but cannot support or refute asymmetry; they stay in the Holm family (denominator
  unchanged) so dropping weak cells cannot raise the power of the others.
