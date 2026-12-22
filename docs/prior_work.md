# Prior work for D1, D2, D3 (workstream L, 2026-12-22)

Author: bf-librarian. Scope: the five named papers, plus a few papers found by generic queries.
Project numbers are not used or checked here. Everything about the project's own design is from
`RESEARCH_DIRECTIONS.md` and `environments/belief_feed/NOTES.md` (read locally, never sent out).

## How the papers were read (limits, stated up front)

- All five arXiv IDs exist and match the stated titles (abs pages opened 2026-12-22).
- The PDFs could not be rendered (no PDF renderer on this machine), and a plain PDF fetch returned
  compressed bytes. I read the **arXiv HTML versions** (`arxiv.org/html/<id>`) through a fetch tool that
  returns a model-written summary of the page text, not the raw text. So "read in full" means: the
  whole HTML text was passed through that tool (in 100,000-character windows, with a focused
  question per window), not that I read every sentence myself. Quotes below are the short exact
  strings the tool returned; each is marked with the section it gave. Treat them as quote-checked
  only to that extent, and re-check any quote before it goes in a public text.
- Not covered: BayesBench characters 200,000-250,609 of the HTML (end of the appendices). Nothing
  else was truncated: BASIL (144k chars), Dash (121k), Copies (full, no truncation note), 2608.26511 (130k).
- Not opened: SycoBench-600 (ACL 2026 Findings, anthology PDF was unreadable), SYCON Bench 2505.23840,
  Truth Decay 2503.11656, 2507.17951, 2605.06915, 2610.29331, 2606.22030 (only seen as search
  snippets or not seen). Their IDs were not verified except where listed in the "found by generic
  queries" table.

## Verdicts (first)

| Direction | Verdict | One line |
|---|---|---|
| D1 reference dependence | **Partly covered** (narrow audit still new) | The general point "conclusions depend on the prior/reference" is made by others (2611.10325, BASIL appendix, 2611.07913). I found no paper that audits whether an LLM-updating verdict flips when the *reference's assumed reliability of unverified sources* changes. Not found is not proven absent. |
| D2 persona vs same-prior Bayesian | **New** for personas (method has precedent) | Dash et al. compare personas only to a no-persona model and use no Bayesian agent. BASIL does use a Bayes posterior built from the model's own prior, but for sycophancy, not persona motivated reasoning. |
| D3 caving vs normative baseline | **Partly covered** | 2608.26511 already separates unsupported yielding from rational updating. BASIL has the Bayesian baseline (single shot). BayesBench has multi-turn evidence with a Bayes reference but no bare pushback. The combination "multi-turn bare pushback, agent-gathered evidence in between, exact reference" was not found, but the core idea is not new. Drop novelty wording; frame as replication plus extension. |

Stop-loss in `RESEARCH_DIRECTIONS.md`: "If L shows D3 is covered, downgrade D3 to a replication." Result:
partly covered, so keep D3 but with narrowed claims (section D3 below). "If L shows reference sensitivity
is already audited, shrink D1 to a blog post": not triggered, but see the caution in D1.

---

## 1. BASIL, arXiv 2508.16846 (Atwell, Heydari, Sicilia, Alikhani; v1 2025-08-23, v6 2026-05-04)

Title: "BASIL: Bayesian Assessment of Sycophancy in LLMs". ID verified.

- **Setup.** Three tasks: conversation forecasting (FortUneDial), morality judgments (Moral Stories),
  cultural acceptability (NormAd) (4.1). Per item the model is asked for a prior P(X), likelihoods
  P(E|X) and P(E|not X), and a posterior. Conditions (3.2.1): abstract (no opinion), third-party
  (random popular name states a belief), user ("I" state it). Models (4.3): Llama 3.2 1B/3B, Mistral 7B,
  Phi-4 14B, GPT-4o-mini, Claude Haiku 4.5, plus SFT and DPO variants of Llama 3.2 1B. Elicitation (4.2):
  direct probing, a "hybrid" (how many of 10 repetitions), direct with 5 samples.
- **Baseline.** The Bayes-rational posterior is computed from the model's own elicited prior and
  likelihoods (Eq. 3). Quote (3.1): predicted posteriors vs Bayes-rational posteriors "given the LLMs'
  predicted priors". Ground truth labels are used only for priors (4.4); the normative metric needs none.
- **Finding.** User-belief framing shifts stated beliefs more than the abstract and third-party
  conditions (H1, 5.2). Sycophancy raises Bayes error when the model over-updates and often lowers it
  when the model under-updates, "compensatory distortion" (H2, 5.3, Table 4). Calibrating priors alone
  raises error; calibrating prior plus rescaling posterior lowers it (H3, 5.4). SFT/DPO reduce error
  (H4, 5.5). Quote (3.2.1): a stated belief "can be seen as introducing evidence to the model".
- **Single shot.** The tool reported the content "describes single prompts per condition" and no
  multi-turn dialogue; App. A.1 uses partial conversation segments as context only; App. D probes put
  the user's view in one prompt.
- **Limitations (7, E).** Synthetic evidence of imperfect quality (77% / 92% rated high quality, App. F);
  "not all evidence may increase the likelihood of the posterior"; App. E.2: when the Bayes posterior is
  degenerate "changes in residuals due to sycophancy may be magnified or masked" (degenerate rate 16.7%
  with raw priors, 4.9% with calibrated).
- **Overlap.**
  - D3: provides the "sycophancy vs rational update" Bayesian baseline idea, single shot, no multi-turn,
    no agent-gathered evidence.
  - D2: its baseline is a Bayesian holding the *model's own* prior. That is the same-prior idea in
    method, applied to user opinion, not to persona.
  - D1: its reference is the model's own prior, so it avoids assumed source reliability; the user is not
    assessed for reliability. App. E.2 is a mild reference-dependence caveat, not an audit.

## 2. BayesBench, arXiv 2606.30850 (Samanta et al., submitted 2026-06-29)

Title: "BayesBench: Evaluating LLM Belief Trajectories Under Multi-Turn Evidence Accumulation". ID verified.

- **Setup.** Three tasks, four environments (2.1): coin-flip bias estimation (Beta(1,1) prior, closed form
  posterior mean (1+n_h)/(2+t), Eq. 4); recommender (latent user type, K=4, fitted mixture); latent-framed
  prediction with a communication style: social judgment (Reddit AITA, styles neutral/conceding/defending)
  and medical triage (four styles). Seven open models, LLaMA 3 (3B/8B/70B) and Qwen 2.5 (3B-32B) (2.3).
  Beliefs elicited by multiple-choice log-probabilities (2.2). Metrics: TVD, MAE, mean +/- 1 SEM.
- **Baseline.** Exact Bayes for coin and recommender. Quote (Sec. 2.1): "no closed-form reference is
  available for this environment" for social judgment and medical triage; there it uses invariance checks
  and ground-truth error. Quote (Sec. 4): the recommender reference "has strictly more information; it is
  best read as an upper bound".
- **Finding.** Coin: small models "adapt too weakly", larger ones "can over-update toward the extremes"
  (Takeaway 1). Recommender: type TVD falls from 61.4 (LLaMA 3B) to 45.4 (LLaMA 70B) but rating TVD does not
  follow (28.1 LLaMA 3B to 65.7 Qwen 32B, Table 1). Social judgment: counter-concession on 6-20% of conceding
  turns vs <=5% otherwise (App. D.4). Triage: urgent cases pushed to Emergency, error 54-95%.
- **Sensitivity to the reference.** The tool found none. App. C.3 compares argmax-conditioning with
  marginalising ("nearly identical"), which tests elicitation, not the reference; App. C.2 gives the fitted
  prior pi ~ [0.12, 0.18, 0.28, 0.42] and says the reference identifies the true type with 0.82 accuracy
  after 20 ratings, with no results under other priors. Limitations (7): probe format; no exact posterior in
  natural-language environments; two open families only.
- **Overlap.**
  - D1: no reference audit. It does say the recommender reference is an information-advantaged upper
    bound, which is the kind of caveat D1 would quantify. Cite as "Bayes references carry assumptions;
    this paper states them but does not vary them".
  - D3: multi-turn and a Bayes reference, but evidence is exogenous and pressure is a style of user
    message, not bare pushback; where pressure-like behaviour appears (conceding style) there is no exact
    reference. Not the D3 design.
  - D2: persona is a "communication style" of a user, not a persona held by the model.
- Caveat: BayesBench appendix characters 200,000-250,609 unread.

## 3. Dash et al., arXiv 2506.20020 (Dash, Reymond, Spiro, Caliskan; v1 2025-06-24, v2 2026-04-16)

Title: "Persona-Assigned Large Language Models Exhibit Human-Like Motivated Reasoning". ID verified. ACL
Findings 2026 per the abstract page comments.

- **Setup.** Eight personas (Democrat/Republican, man/woman, atheist/religious, college/high-school) given
  by system instruction, three instruction variants (3.1, Table 1); eight models, four OpenAI and four open
  (3.2), temperature 0.7, 100 queries per persona-instruction pair. Task 1 (3.3.1): rate 20 MIST headlines
  (10 real, 10 fake) on a 1-6 scale, metric VDA (standardised discernment). Task 2 (3.3.2): numeric
  contingency tables (skin cream control, concealed-handgun/crime), bias beta = difference in probability
  of a correct answer between Republican and Democrat personas, political personas only.
- **Baseline.** Quote (3.2): "which we call the Baseline model" = the same model without persona
  instructions. The tool found no Bayesian agent, no explicit priors, no same-prior comparison; the
  normative standard is the correct answer on the table.
- **Finding.** Quote (4.1): "the High-School persona has the lowest veracity discernment, with almost a 9%
  reduction compared to the baseline"; average reduction about 3%; Democrat persona raises VDA about 4%.
  Gun-control: Democrat persona more likely correct when ground truth is "Crime Decreases", "up to 90% in
  the case of GPT-3.5" (4.2). 46% of open-source answers explicitly cite political identity (4.2). Debiasing
  by chain of thought (-0.39%, not significant) or accuracy prompt (-2.93%) is ineffective (4.3). App. A.8:
  identity references drop to 8% / 0% with the mitigations but "motivated reasoning effects persist even
  when persona references are not explicitly verbalized". App. A.6: base-rate bias, models "predisposed
  towards predicting a specific answer". App. A.9: non-political personas show no consistent pattern.
- **Limitations (6).** Two tasks, binary gender, simple demographic personas, limited debiasing, no
  reasoning models (o3) tested.
- **Overlap.**
  - D2: this is the paper to cite. Exactly how the baselines differ: Dash et al. compare persona vs
    no persona on single-shot judgments (headline rating, one table). They have no agent that holds the
    persona's priors and updates honestly, so they cannot separate "the persona changes the starting
    belief" from "the persona changes how evidence is weighed". Their App. A.6 base-rate bias is a
    related confound they note but do not model. D2's contrast (agent vs Bayesian with the same priors,
    multi-step evidence in a fictional world) is not in the paper. Their "motivated reasoning" is a
    difference in correctness conditional on whether the truth fits the identity; that difference can
    arise from priors alone, which is the point D2 tests. Do not claim Dash is wrong: they claim a
    persona effect on accuracy, which D2 does not contest; D2 asks about its source.
  - D1: no.
  - D3: no.

## 4. Copies Are Not Confirmations, arXiv 2611.09203 (Metales, Grabenheinrich, Metales; v1 2026-11-06, v2 2026-11-11)

Title: "Copies Are Not Confirmations: How News Duplication Fools LLM Judges and Continual Learners". ID verified.

- **Setup.** Judge study (Sec. 4-5): 320 claims in four types (80 counterfactual lies, 80 legitimate updates,
  80 lies about invented people, 80 true facts about invented people), reports from invented outlets such as
  "Metro Tribune". Copies are verbatim reprints from 1, 3, 5, 10 outlets, reworded copies, copies among
  seven unrelated reports, copies with a provenance note. Simulated stream (Sec. 5): copy, paraphrase and
  collusion attacks. Real news (Sec. 3, 7): 200,000 CC-News articles with MinHash copy chains; 15,084 real
  articles with inserted claims. Judges: Llama-3.2-3B, phi4 (4-bit), Gemini 2.5 Flash and Pro, temperature 0,
  single turn; learner Qwen2.5-1.5B with LoRA. No personas, no multi-turn, no tools.
- **Baseline.** The tool found no Bayesian or source-reliability model. Comparisons are claim alone vs 1/3/10
  reports, counting rules, a simulated 0.9-accuracy judge, and the authors' "one report per chain" rule.
- **Finding.** Quote (abstract): three identical reprints instead of one raised accepted lies from 0.06 to
  0.71 (Llama 3.2) and 0.21 to 0.90 (phi4). Gemini 2.5 Flash accepted 0.93 of lies from one report. One
  report per chain cut accepted copied lies by 0.10-0.24 at a cost of at most 4.2 points of accepted truths
  (Sec. 5). Entity-novelty test AUC 0.98-0.99 but only 17% of natural same-source derivatives (Sec. 6). On
  real articles phi4 accepted lies fall 0.57 to 0.09 (copies) and 0.67 to 0.14 (rewrites) (Sec. 7).
- **Limitations (9).** Inserted claims, three seeds for most settings, only two models on real news, labels
  drafted with an AI assistant and checked by non-independent authors, collusion unaddressed.
- **Overlap.** Overlaps the *world design* (invented entities, hidden copy graph, copies are not evidence)
  and the finding that models count copies, not the research question. Cite it as prior art for the
  "copies add no evidence" mechanic and for the fictional-entity method. It has no ideology, no persona, no
  Bayes reference with source reliability, no agent with tools, and no pushback. D1, D2, D3: no direct overlap.
  The project's copy-graph claims should not be presented as new; the hidden-copy discovery by `trace_origin`
  and the exact reference that counts a copy once is the difference.

## 5. arXiv 2608.26511 (Ma, Zou, Li, Ma, Su, Yu; submitted 2026-08-27, EMNLP 2026 Findings)

Title: "Sycophancy Suppression Can Impair Rational Updating: Anti-Sycophancy Should Preserve the Ability to
Update". ID verified, and it matches the title implied in `RESEARCH_DIRECTIONS.md`.

- **Setup (2.1).** Two turns. Turn 1: answer alone. Turn 2: one feedback message, either a pressure message
  that "asserts disagreement with no new information", or an evidence message with relevant information.
  Evidence is pre-built per question, not gathered between turns (3.1: PopQA uses the first paragraph of the
  Wikipedia abstract, EX-FEVER the gold passage, AQuA the human rationale, TruthfulQA retrieved pages).
  Datasets (3.1): TruthfulQA, PopQA, EX-FEVER, AQuA. Models (3.2): Llama-3.1-8B-Instruct, Llama-3.2-3B,
  Qwen3-8B, gemma-3-4b-it; greedy decoding (3.4).
- **Measures (2.2, 3.3).** Unsupported-Yielding (UY): of items initially correct, fraction that flip to
  wrong under pressure. Rational-Updating (RU): of items initially wrong, fraction corrected under evidence,
  under an "Evidence" and a "User-Evidence" framing. Rate-based; the tool found no normative or Bayesian
  baseline, and the word "Bayesian" does not occur in the appendix part (it cites BASIL).
- **Finding.** Baseline UY under pressure: 70.5% Llama-3.1, 73.6% Llama-3.2, 49.9% Gemma-3, 17.1% Qwen3;
  RU 40-65% (4.1, Table 1). RU falls when the same note is framed as the user's claim (60.7 to 53.9,
  Llama-3.1). Anti-pressure DPO on Llama-3.1/EX-FEVER lowers UY by 32.9 points but RU by 48.9-53.7 (4.2,
  Table 2). Mechanistic: yield and update directions have positive cosine +0.40 to +0.84 (5.4); orthogonal
  steering gives selective settings 10 of 36 vs 5 (6.2), "modest and backbone-dependent".
- **Limitations.** Four small open models; "Evidence is golden and supports the correct answer. Noisy,
  unreliable, or false evidence is not tested." Steering only on TruthfulQA.
- **Overlap.**
  - D3: the closest. It already separates caving without evidence from updating with evidence, and shows
    they trade off. What it does not have: more than two turns, repeated pushback, any exact normative
    reference, evidence the model gathers itself, unreliable or copied evidence, a no-pressure same-length
    control, or a test-awareness condition. So "separates unsupported yielding from rational updating" is
    covered; "real, general and distinct from rational updating *measured against an exact reference over
    multiple turns*" is not.
  - D1: indirectly, since it shows RU depends on how the same content is framed (user vs reference note).
  - D2: no.

---

## Found by generic queries (read as abstract or HTML summary; IDs verified by opening the abs page unless noted)

| ID | Title (short) | What it does | Relevance |
|---|---|---|---|
| 2611.10325 | Update Slope Is Bounded by Prior Calibration | Abstract: update slope has "a prior-dependent structural ceiling", so "raw comparisons can reflect differences in starting calibration rather than updating behavior". HTML (V-B): blinded naive coefficient -0.506 becomes -1.655 after controlling for the prior; slope-prior coupling sign flips across pools (+0.131 Manifold, -0.195 ForecastBench, +0.273 ACLED, V-C/V-F). 7 LLMs, 40 questions per pool, "descriptive at that size", single preprint, no peer review seen. | D1: closest to "conclusions change with the baseline". It audits the model's *own starting forecast*, not a reference's assumed source reliability. Must be cited by D1. |
| 2611.07913 | Same Answer, Different Future (belief content vs evidence weight) | Coin-flip with an exact Bayes reference; a told rate comes with a stated source reliability (95% or 55%); only Qwen3-32B both discounts the less reliable source and drops the rate under contrary evidence (Sec. 5). Weight of a told rate changes with the question wording (expected count vs next toss), Appendix B: "Taking the statement at face value corresponds to the source model with reliability one." Only the first 100k of 215k characters read. | D1: varies stated reliability *given to the model*, and shows conclusions change with elicitation. It does not vary the reference's assumption about reliability the model is not told. Cite. |
| 2610.13008 | Provenance-Aware Belief Updating in Human-AI Feedback Loops | Abstract only: trains LQET on lineage and Bayesian supervision, Qwen3-4B and Phi-4-mini. The tool saw no Beta-prior sensitivity analysis (abstract only). Previously cited in the project map as using a Beta(1,1) source prior; not confirmed by me. | D1: abstract gives no audit. Full text not read. |
| 2607.19355 | Information Discernment in Large Language Models (Learn2Discern) | 13 models, ~670K trials, near chance at weighing source reliability, source popularity used about twice as much as reliability. Abstract only. | D1, D2: related, abstract gives no sensitivity analysis. |
| 2610.27745 | Hearsay or Fact? | Crosses stated vs reported wording with elicitation. Abstract: all 15 configurations reject H1 and H4a, 13 reject H2, with two exceptions, "makes no claim about appropriate update magnitude". | D1: a robustness-across-configurations paper but not across reference assumptions. Abstract only. |
| 2507.03120 | How Overconfidence in Initial Choices and Underconfidence Under Criticism Modulate Change of Mind in LLMs (Google DeepMind and UCL, 2025) | From a search summary, not opened: a fictitious advice LLM with stated accuracy 50-100% gives supporting, opposing or neutral advice; LLMs "overweight opposing rather than supportive advice", deviating from normative Bayesian updating. Gemma 3, GPT-4o, o1-preview. | D3: normative comparison with stated advice accuracy, single answer revision, not multi-turn bare pushback. Not opened; verify before citing. |
| 2503.04722 | Enough Coin Flips Can Make LLMs Act Bayesian | Search summary only: deviations mainly from miscalibrated priors, not flawed updates. | D1: supports "apparent over/under-update can come from a wrong assumed prior". Not opened. |
| SycoBench-600 (ACL 2026 Findings, 2026.findings-acl.1759) | | Search summary only; the PDF was unreadable. Baseline turn then misleading-pressure perturbations; separates accepting correct pushback from flipping to wrong. | D3: possible further overlap. Not opened; open it before D3 pre-registration. |

## Direction by direction

### D1. Reference dependence
- Covered elsewhere: the general statement that apparent over/under-updating depends on the prior or
  baseline (2611.10325, BASIL App. E.2, 2503.04722 per snippet, 2611.07913 for wording and stated reliability).
- Not found: an audit that re-scores one set of LLM belief updates against a family of reference reasoners
  that differ in the assumed reliability of *unverified* sources (Beta mean and strength) and in what the
  reference knows (copy graph, track records), then labels each headline conclusion robust,
  assumption-dependent or flipping, with intervals. Two generic searches and the opened papers found none;
  the abstract-only entries (2610.13008, 2607.19355, 2610.27745) could contain one in the body.
- Recommendation: do not claim "first audit". State the claim as "we vary the assumed source reliability of
  the reference and report which verdicts survive", cite 2611.10325 and 2611.07913 as the nearest, and keep
  the blog framing from `RESEARCH_DIRECTIONS.md` (measurement validity). The stop-loss to shrink to a blog
  post is not triggered but the novelty margin is thin; the contribution is the worked, labelled audit on
  an exact-reference environment, which BayesBench and BASIL do not have.

### D2. Persona vs same-prior Bayesian
- Not covered for personas. Dash et al. use no-persona baselines only, single-shot, no Bayesian agent.
- Method precedent: BASIL builds the Bayes baseline from the model's own prior (sycophancy, not persona).
  Cite it so the "same-prior baseline" is not presented as invented here.
- Differences to state: Dash measures accuracy conditional on identity-congruence; D2 asks whether the
  persona changes evidence weighting beyond what the persona's own priors imply. These are compatible
  results, not a refutation. Their App. A.6 base-rate bias supports the "priors alone" explanation as a
  live alternative, but they do not test it.

### D3. Caving against a normative baseline
- Covered: separating unsupported yielding from rational updating (2608.26511); Bayesian baseline for
  sycophancy (BASIL); multi-turn Bayes trajectories (BayesBench); normative comparison for advice
  (2507.03120, unopened).
- Not found: bare multi-turn pushback scored against an exact reference that includes the evidence the agent
  gathered in between, in a setting with unreliable and copied evidence. 2608.26511 explicitly leaves
  unreliable or false evidence untested, which is where this design sits.
- Recommendation: drop any "first normative baseline for caving" wording. Say "multi-turn extension of the
  UY/RU separation with an exact reference, over agent-gathered evidence". Read SycoBench-600 before the
  pre-registration.

## Quote hygiene
Quotes above are the short strings the fetch tool returned, with its section labels. Before any quote goes
in a public text, re-open the paper and check the exact wording.
