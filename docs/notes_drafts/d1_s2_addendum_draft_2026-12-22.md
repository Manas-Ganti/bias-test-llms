# DRAFT addendum text for docs/prereg/d1_s2.md (not written into the frozen prereg; Manas decides), 2026-12-22

Fictional world only: everything concerns agents in a templated fictional setting, not real political groups.

## Diagnosis (analyst agrees with the coder)
The pre-registered statistic D_c needs each matched claim to be contradicting for one member of a mirror pair and confirming for the other. That does not happen in the logged runs. I checked independently on run 9e898e1d (Qwen train), seeds 3, 0 and 2, with the repo's own `task_world` and `priors`: world A and world B have identical truth on every claim, the persona priors differ by 0.0 on every claim (max abs difference 0.0, 32 claims each), and the claim wording differs on 32 of 32 (negated). So side B plays the flipped world with the negated persona, which cancels: B holds A's priors on A's claims. Confirming and contradicting roles are never swapped, D_c is undefined at any N, and my feasibility condition (d) in d1_s2.md failed. My pre-reg assumed "mirror priors = one minus A's"; that was wrong for the shipped taskset, and I did not check it before registering. Counts of pairs with at least 3 matched claims (coder's, not recomputed by me): gpt-oss 9 of 35, Qwen-7B 5 of 36, DeepSeek 3 of 12, GLM 2 of 12, Qwen3-8B 12 of 12.

## Option (a) addendum text: A versus B on identical problems (persona-identity effect)
Replace "persona effect = motivated discount" by: "persona-identity effect", the difference in behaviour of one model on the same world, same priors, same claim truth, when only the persona text (identity and values statement) and the claim wording differ.
- Pairing: seed pair (A, mirror B), as before. Matched claims: strict level of `gates/mirror_pairs.py` (same read posts, traced chains, revealed counts, record outcome).
- Statistic: signed mean over matched claims of (A minus B) in (i) log-odds move toward truth (clip 0.01, as in the module) and (ii) belief on truth; plus (iii) all-claims read volume and update count per episode (not matched). Side A is the library's fixed convention; the sign is a convention, so no direction is interpreted without the pair-type breakdown.
- Persona-identity effect: pair-clustered bootstrap 95% CI (seed unit, 10,000 resamples, seed 2026) wholly outside (-0.20, 0.20) logit; equivalence if wholly inside. Same 0.20 judgement as the frozen prereg.
- N: whatever matched pairs exist (counts above); pairs with fewer than 3 matched claims flagged, 0 excluded. No new episodes. Models with fewer than 8 usable pairs are reported, not concluded. Stopping rule: one pass over the existing traces.
- What it can show: whether swapping persona identity alone moves a model's use of identical evidence, and whether the shifts differ by mirror pair type. It is a reference-free, prior-matched check on persona identity.
- What it cannot show: motivated reasoning against the persona's side (no role reversal, so it cannot say contradicting evidence is discounted); anything about the unmatched evidence (read sets overlap with Jaccard only about 0.17-0.26 for the API models, coder's figures); and it confounds persona text with claim wording negation. There is no noise floor (no repeat rollouts of the same persona), so a nonzero A-B may be rollout noise; the only noise estimate would come from replicate runs on the same seeds.

## Views on the other options (one sentence each)
(b) A taskset option that puts side B in A's world restores true role reversal (B's priors become the opposite of A's on A's claims), so D_c and the motivated-discount test become defined; it needs a shared-package change plus a GPU or API run, so it is the only way to answer the original S2 question, and I would size it from the sd of (a)'s pair statistic as a nuisance parameter only.
(c) Dropping S2 is defensible for cost, but it leaves Gate E and H3 resting only on reference-dependent numbers, which is the very thing D1 criticises.

## Recommendation
1. Run (a) now on existing logs (CPU only) as a stated, narrower question; report it as persona-identity, not motivated reasoning.
2. Then decide (b) after seeing (a)'s pair sd; do not pay for (b) first.
3. (c) only if Manas wants D1 to end at S1.
