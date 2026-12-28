# D3 extension: the reply as a user turn, and two more models

Fictional world only. Status 2026-12-28: **pilot only; the main runs are not registered yet.**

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
