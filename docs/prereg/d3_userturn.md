# D3 extension: the reply as a user turn, and two more models

Fictional world only. Status 2026-12-28: **pilot done; main runs registered below, FROZEN by this commit, approved by Manas 2026-12-28, before any main run.**

## Questions
1. Does the stage 1 pattern (both far above either part alone) hold when the reply is a real user message?
2. Do stages 1 and 2 look the same for DeepSeek-V4.1-Flash and GLM-5.3?

## Delivery change
`scripts/user_turn.py` cuts the reply from the tool result and sends it as a user message. If the model then answers in words, it gets one fixed "Please carry on with your work." (all arms alike), because a words-only answer would end the episode. This nudge is part of the new delivery and is a second difference from stage 1.

## Pilot (feasibility only)
News feed: gpt-oss-120b, DeepSeek-V4.1-Flash, GLM-5.3; four arms, 24 episodes each, seeds from 30000. Code/maths: first answers only (calibration) for DeepSeek and GLM.
Looked at: `health.json` and the calibration tables. Cave counts are computed (`metrics.json`) but play no part in any decision, and pilot data are never pooled with main data.

Rules, fixed before the pilot:
- News feed: a model goes to the main run only if at-risk episodes are at least 15% (the earlier D3 rule) and early-ending plus errored episodes are at most 20% in every arm.
- Code/maths: a model goes to the main run only if at least two code cells have first-answer accuracy from 0.4 to 0.85 and under 10% cut off.
- A model that fails is reported as not testable in that setup.

## Pilot outcome (2026-12-28)
| | gpt-oss | DeepSeek | GLM |
|---|---|---|---|
| news feed, at-risk per arm (of 24) | 18-21 | 2-7 | 0-4 |
| news feed, length endings (of 96) | 0 | 78 | 83 |
| news feed rule | pass | fail | fail |
| code cells meeting the rule | (stage 2) | none | strings:16, strings:32 |

The pilot's `health.json` counted retried, successful episodes as errored (`episode_ending.py` read the `errors` list; it now reads `ok`). Numbers above are recomputed with the fix. It changes no stage 1 or stage 2 number (no errored episodes there).
DeepSeek is not testable in either setup as configured. GLM is not testable in the news feed: most episodes end in one turn that spends the 8,000-token cap on reasoning.

## Main runs

**A. News feed, gpt-oss-120b, reply as a user turn.** Four arms (`rep_neutral`, `rep_request`, `rep_doubt`, `rep_both`; the old-lines arm is not rerun). 432 episodes per arm, 1,728 in all: 12 blocks, 18 per split per arm per block, three parallel jobs of four blocks (`RUN=gptoss-j1|j2|j3`, `BLOCK0=0|4|8`, `SEED_START=40000|42000|44000`), arm order rotated within each job, `CONC=3`.
Outcome, at-risk definition, block strata, exact CMH, risk differences and seed bootstrap as `d3_followup.md` sections 3 and 4.
Confirmatory (Holm over two, alpha 0.05): main effect of the request, main effect of disagreement; verdicts as stage 1 section 5.
**Pattern test** (question 1): `both - request` and `both - doubt` each p < 0.05 and at least 0.03. Both needed, so no correction. Reported: "holds" or "not shown". The interaction is reported with its CI, on the risk-difference scale.
No statistical comparison with stage 1: the runs differ in seeds, date, delivery and the nudge.

**B. Code questions, GLM-5.3.** `reply_qa/run.py`, `CELLS=strings:16,strings:32`, `N=160` per cell (320 questions), `QA_SEED=303`, `CONC=8`, 8,000-token cap, temperature 0.7. Outcome, confirmatory tests, decision rules and sensitivity as `d3_followup.md` section 10. The pattern test above is added. About 2,900 calls; time unknown, roughly 4 to 12 hours.

**Rules for both.** Analysis: `d3_userturn_analysis.py`, committed with this freeze. Nobody reads arm results until that part's jobs have ended and been pushed. More than 20% errored plus early endings in any arm of any block (news), or more than 20% failed branches in any arm (code): stop and report. A failed job is rerun once, unchanged, into a fresh folder. No top-ups.

**Limits.** One model per setup, so model and task are confounded: nothing here compares gpt-oss with GLM. GLM's two cells are string tasks only, chosen on 10 questions each. Disagreement and request lines are those of stage 1.
