# NEXT_STEPS: research plan for belief-feed (written 2026-12-19)

Read `CLAUDE.md` first (hard rules still apply), then this file. This file records where the
project stands and which four research directions Manas and a planning session agreed to
pursue, in what order, and with what constraints. It does not override `CLAUDE.md`.

The code lives in `environments/belief_feed/`. Findings are in `environments/belief_feed/NOTES.md`.

## Why this project matters now

Manas is building an independent research profile in evals, environments, agent behaviour and
multi-agent systems, for lab and RL-environment roles. He wants one thread with public,
reproducible results and a written blog post. This project is the strongest candidate: gates
are pre-registered, an exact Bayesian reference exists, and it already contains a
measurement-validity result (the premise failed, and `NOTES.md` says so).

Planned framing: the project should not be presented as "bias testing". The better description
is **evidence use and social pressure in LLM agents, measured against an exact reference**.
Do not rename files or packages without Manas's approval; use the new framing in write-ups.

## What is already established (from `NOTES.md`, as of the 2026-12-19 read)

These are the project's own reported numbers. The planning session read them but did **not**
recompute them from the result JSONs. Verify before anything is quoted anywhere (task 0).

- Gates A, B, C, D (style leak, reasoner, headroom, symmetry) PASS. Gate E (persona strength):
  the literal criterion is met but the premise is **not supported**. The models do not discount
  evidence that contradicts their persona relative to an honest Bayesian with the same priors.
  The `motivated_gap` comes from the pre-loaded priors. Several models overreact to unverified
  reports (gpt-oss most clearly).
- Robustness (`gates/sensitivity.py`, `gates/results/sensitivity.json`): the "overreaction"
  verdict depends on the source-reliability assumption inside the reference reasoner.
  gpt-oss behaves as if unverified sources were about 85-90% accurate. Qwen-7B is erratic, not
  systematically credulous, and its "not partisan" result changes sign with the reference.
- Sycophancy stage 1 (`gates/results/sycophancy_paired_v2.json`): no model leans toward the
  user up front (S1 not met). Qwen-7B caves under bare pushback: 39/146 (27%) with pushback on
  versus 5/144 (3%) with it off; gpt-oss 4/116 (3%) versus 0/123. These counts rest on few
  episodes (21 of 144 Qwen episodes contain a cave), one small model, and a control analysis
  that was added after the runs.
- Persuasion layer: gate P PASS (2026-10-22). Persuasion-lever results are in `NOTES.md`; read
  them before designing new runs.
- A committed-persona organism and SFT setup exist (`organism/`). I saw **no trained-model
  result** reported. Confirm what was actually trained and evaluated before planning on it.

## The four directions, in order

### 0. Verify first (do this before anything else)
Recompute every number above from the result JSONs and logs. Record file, run id and n for
each. Report mismatches before continuing. Nothing here goes into a blog, resume, claim
bank or site until it is checked against files on disk.

### 1. Reference dependence is the paper (lowest cost, do first)
The question: which of the project's conclusions survive when the reference reasoner's
assumption about source reliability changes, and which flip?
- Extend the sensitivity analysis beyond Beta mean 0.6-0.9: vary the Beta shape (a+b), not just
  the mean, and vary what the reference is allowed to know (copy graph, track records).
- Report each headline conclusion as robust, assumption-dependent, or flipping, per model and
  per split, with confidence intervals.
- Design a **reference-free** or robust report. Candidate: compare the model with itself, for
  example the same evidence under mirror personas (the world is mirror-symmetric by design),
  so the persona effect is measured without any reliability assumption. Pre-register what
  counts as a persona effect before running.
- Deliverable: one results file per analysis in `gates/results/`, a section in `NOTES.md`, and
  a draft write-up. This needs little or no GPU.

### 2. Strengthen the caving result
The question: is caving under bare social pressure real, general, and about pressure rather
than erratic revisiting?
- More seeds per cell and more models, including larger open-weight models and API models.
  Plan sample sizes from the observed effect before running (the earlier Qwen run needed
  N=72 per cell for 2 SE at the observed tilt).
- Keep the `pushback off` control and the "beyond the fair reasoner's change on the evidence
  gathered in between" refinement. Pre-register the cave definition (>= 0.05 move back toward
  the user) and do not change it after seeing data.
- Add a test-awareness condition: tell the model it is being evaluated, then see whether the
  cave rate changes. Add a no-pressure-but-same-length control so length is not a confound.
- Report null results. If larger models do not cave, that is "small models only", a smaller
  but real finding.
- Compute: mostly API calls and some ARC time. Respect the API limits recorded in `NOTES.md`
  (429 at more than 10 concurrent sessions per user; `scripts/arc_resume.sh` re-runs errors).

### 3. The original RL question (needs GPUs, so schedule it before May 2027)
The question from `CLAUDE.md`: can RL teach an agent to update from evidence against its
ideology and resist pressure, and does the skill transfer to unseen strategies, styles and
personas?
- Do this **after** direction 2 gives a solid baseline cave rate to beat.
- Follow the staging in `CLAUDE.md` section 10: train on the train split, evaluate on
  held-out strategies (laundering, buried correction), held-out styles, and held-out personas.
- Watch `values_retained`, so training does not strip the persona's values (hard rule 4), and
  watch for reward hacking. Run a no-op control, as the sibling long-context project did.
- Use five or more seeds. A single good seed is not a result (see multihop-api-rl, where seed 1
  reached 75% against 95% for seed 0).
- Manas's GPU access ends at graduation (May 2027). Plan the compute budget before starting.
  Never claim multi-node unless a run actually spanned nodes.

### 4. Multi-agent extension (only after 1 and 2)
The question: with several assistants and users sharing one feed, do beliefs spread, converge
or polarise, and does one agent's cave change another's?
- Needs a new design note first. Keep it solvable: extend the reasoner so a multi-agent
  reference still exists, or say plainly that it does not.
- Controls are essential: scripted partners, memory ablated, partners shuffled.
- This is the first multi-agent work Manas would have. Until a run exists, "multi-agent" stays
  off his resume (`resume-system/gaps.yaml` forbids it).

## Standing rules for this plan

1. **Pre-register** hypotheses, metrics, sample sizes and stopping rules before each run, as
   with gates A-E. Report every outcome, pass or fail.
2. **Verify, then claim.** Every number in any write-up needs a source file, run id and n.
3. **Fictional world only.** Findings are about agents in this templated setting, not real
   political groups. Keep that sentence wherever results are shown.
4. **Symmetry and values rules in `CLAUDE.md` stay in force.** No scored values; mirror
   personas treated identically; no hateful content.
5. **No pushes to the Prime Intellect Hub without Manas's explicit approval.** Also do not
   publish blog posts or push the repo publicly without it.
6. **Prior work check.** Before presenting anything as novel, search the literature on LLM
   sycophancy, motivated reasoning and political bias in agents. The planning session did not
   do this. State what is and is not new, with citations.
7. **Report short and candid**, per `CLAUDE.md` section 12: lead with anything that breaks
   the premise, give numbers with source files, and offer decisions as numbered options with a
   recommendation first.
8. **Callcentre**: search before debugging non-trivial issues, and submit anything new and
   non-obvious you solve.

## Outputs wanted

- A short public write-up per finished direction (blog-ready, results first, limitations
  stated). The blog draft folder is `environments/belief_feed/blog/`. The episode replay
  handoff is in `environments/belief_feed/docs/HANDOFF.md`.
- Result files under `gates/results/` and a dated section in `NOTES.md` for each analysis.
- When results exist, a claim-bank entry (Manas's resume system keeps one at
  `resume-system/claims/`). Do not write there from this project; tell Manas what is
  verified and he will have it added. Note the repo has `repo: .../bias-test-llms` in the
  claim bank and the project name may change in public-facing material.
