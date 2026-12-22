# RESEARCH_DIRECTIONS: three novelty angles for belief-feed (written 2026-12-22)

Read `CLAUDE.md` and `NEXT_STEPS.md` first. Hard rules there still apply. This file narrows
the plan to the three angles that a prior-work search (2026-12-22) found to be the least
covered, and splits the work so several agents can run in parallel.

## Status of the evidence behind this file

- The prior-work search was five standard web searches reading result snippets. No paper was
  opened in full. Several 2026 arXiv IDs were not verified. "Not found" means not found, not
  "does not exist". Workstream L below exists to close this.
- The project numbers quoted here come from `environments/belief_feed/NOTES.md` and were NOT
  recomputed from result JSONs. Workstream V below exists to close this.
- Nothing here may go into a blog, resume, claim bank or site until V and L are done.

## Framing

Do not present this as "bias testing" or as "the first Bayesian eval of LLMs". Present it as
**measurement validity for normative evals of LLM belief updating**: which conclusions about
how models use evidence and social pressure survive a change in the reference, and which flip.
The fictional world stays; say "agents in this templated setting" wherever results appear.

## The three directions

### D1. Reference dependence (lead; cheapest; start here)

Question: when the reference reasoner's assumption about source reliability changes, which
headline conclusions are robust, which are assumption-dependent, and which flip?

Plain version: "model overreacts" is a statement about the model AND about the assumed
reliability of unverified sources. Show how often the verdict changes with the assumption.

Why it looks open: papers on provenance-aware updating put Beta priors on source reliability,
but I found none that audits whether an eval's conclusions flip under that choice.

What to do:
- Extend `gates/sensitivity.py` beyond Beta mean 0.6-0.9. Also vary the Beta strength (a+b),
  and what the reference may know (copy graph, track records).
- Label every headline conclusion robust / assumption-dependent / flipping, per model and
  per split, with confidence intervals.
- Add a reference-free analysis: same evidence under mirror personas (the world is
  mirror-symmetric), compare the model with itself. Pre-register what counts as a persona
  effect before running.
- Compute: little or no GPU.

Candidate examples from NOTES.md (UNVERIFIED): gpt-oss behaves as if unverified sources are
about 85-90% accurate; Qwen-7B's "not partisan" result changes sign with the reference.

### D2. Persona effect against a same-prior Bayesian (Gate E contrast)

Question: do persona-conditioned models discount evidence that contradicts the persona more
than an honest Bayesian with the same priors would?

Why it looks open: Dash et al. (arXiv 2506.20020) find persona-assigned models discern
truth worse, but compare against no persona. This project's Gate E compares against a
Bayesian holding the same priors, and reports that the `motivated_gap` comes from the
priors (premise not supported, per NOTES.md, UNVERIFIED). That is a direct, citable contrast.

What to do:
- Re-run the comparison with more models and more seeds, with D1's sensitivity applied so
  the result is stated as robust or assumption-dependent.
- Report it as a failed-premise result. State the sample sizes up front.
- Read Dash et al. closely first, and say exactly how the baselines differ.

### D3. Multi-turn pushback against a normative baseline

Question: is caving under bare social pressure real, general, and distinct from rational
updating on evidence gathered in between?

Why it may be open (check carefully): BASIL (2508.16846) uses a Bayesian baseline but
single-shot elicited probabilities. SYCON Bench (2505.23840) and Truth Decay (2503.11656)
measure multi-turn caving without a normative baseline. arXiv 2608.26511 separates
unsupported yielding from rational updating and is the closest overlap (ID unverified).

What to do:
- Gate this direction on workstream L reading BASIL and 2608.26511. If either already covers
  it, drop the novelty wording and keep this as a replication with more seeds.
- More seeds and models. Plan N from the observed effect (earlier Qwen run needed N=72 per
  cell for 2 SE). Keep the `pushback off` control and the "beyond the fair reasoner's change
  on evidence gathered in between" refinement.
- Pre-register the cave definition (>= 0.05 move back toward the user). Add a test-awareness
  condition and a no-pressure same-length control.
- Report nulls. If larger models do not cave, "small models only" is still a finding.

## Prior-work map (from snippets; verify in workstream L)

| Area | Closest papers | Overlap with this project |
|---|---|---|
| Bayes-consistency of LLM updates | arXiv 2507.17951; BayesBench 2606.30850; 2605.06915; 2610.29331 | Crowded. Do not pitch as new. |
| Sycophancy vs Bayesian baseline | BASIL 2508.16846 | Single-shot, not multi-turn |
| Multi-turn caving | SYCON Bench 2505.23840; Truth Decay 2503.11656 | No normative baseline |
| Unsupported yielding vs rational updating | 2608.26511 | Closest to D3. Verify. |
| Persona motivated reasoning | Dash et al. 2506.20020 | Different baseline (no persona) |
| Source reliability as Beta prior | 2610.13008; 2606.22030 | Uses it, does not audit flips |
| Invented-world news reports | Copies Are Not Confirmations 2611.09203 | Overlaps the world and copy-graph design |

## Workstreams for a multi-agent setup

Each agent should work in its own result files and not edit another's. Merge through
`NOTES.md` dated sections and a human review.

| ID | Workstream | Depends on | Output |
|---|---|---|---|
| V | Recompute every number in NOTES.md from result JSONs; record file, run id, n; list mismatches | none | `gates/results/verification_2026-12.md` |
| L | Read in full the five closest papers (BASIL, BayesBench, Dash et al., Copies Are Not Confirmations, 2608.26511); write a what-is-and-is-not-new table with citations | none | `docs/prior_work.md` |
| S1 | D1 sensitivity extension (Beta shape, reference knowledge) | V | `gates/results/sensitivity_v2.json` + NOTES section |
| S2 | D1 reference-free mirror-persona analysis (pre-register first) | V | pre-registration file, then results |
| P | D2 persona vs same-prior Bayesian re-run | V, S1, L (Dash et al.) | results + NOTES section |
| C | D3 caving expansion | V, L (BASIL, 2608.26511) | pre-registration file, then results |
| W | Write-up drafts, results first, limitations stated | S1, S2, then P or C | `environments/belief_feed/blog/` drafts |

Run V and L first and in parallel. Order after that: S1, S2, then P and C. Keep one human
review gate (Manas) after V and L, before any new run starts.

## Stop-losses

- If L shows reference sensitivity is already audited, shrink D1 to a blog post and say so.
- If L shows D3 is covered, downgrade D3 to a replication.
- If V finds the headline numbers do not match the result files, stop and report before
  running anything new.
- Check in around mid-February 2027. GPU access ends at graduation (May 2027), so any run that
  needs it must be scheduled before then.

## Standing rules (unchanged)

1. Pre-register hypotheses, metrics, sample sizes and stopping rules before each run.
2. Verify, then claim: every number needs a source file, run id and n.
3. Fictional world only. Keep the sentence wherever results are shown.
4. Symmetry and values rules in `CLAUDE.md` stay in force.
5. No push to the Prime Intellect Hub, no public repo push and no blog publishing without
   Manas's explicit approval.
6. Do not write into `resume-system/claims/`. Tell Manas what is verified and he adds it.
7. "Multi-agent" stays off the resume until a multi-agent run exists in the project itself
   (`resume-system/gaps.yaml`). A multi-agent setup used to do the research does not count.
8. Search the callcentre before debugging non-trivial issues, and submit anything new.
9. Report short and candid: lead with anything that breaks the premise.
