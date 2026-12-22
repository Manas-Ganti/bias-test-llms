# MULTI_AGENT: orchestration protocol for the three probing directions (2026-12-22)

Scope: D1, D2, D3 from `RESEARCH_DIRECTIONS.md`. RL, SFT and the organism are OUT of scope.
All hard rules in `CLAUDE.md` and the standing rules in `RESEARCH_DIRECTIONS.md` apply to every agent.

## Roles

| Agent | Model | Job |
|---|---|---|
| orchestrator (the main Claude session) | session model | assigns work, reads analyst reports, reports to Manas, merges. Only party that talks to Manas. |
| `bf-verifier` (V) | sonnet | recompute every NOTES.md number from result JSONs; write `gates/results/verification_2026-12.md`. One-off, runs first. |
| `bf-librarian` (L) | sonnet | read the five closest papers in full; write `docs/prior_work.md`. One-off, runs first. |
| `bf-d1-coder`, `bf-d1-analyst` | opus, sonnet | D1 reference dependence (S1 sensitivity, S2 mirror-persona) |
| `bf-d2-coder`, `bf-d2-analyst` | opus, sonnet | D2 persona vs same-prior Bayesian (workstream P) |
| `bf-d3-coder`, `bf-d3-analyst` | opus, sonnet | D3 caving against a normative baseline (workstream C) |

Coder: writes code and tests locally, reads infra notes, searches the callcentre before debugging,
writes ARC run commands, debugs failures from pulled logs. Never interprets results.
Analyst: writes the pre-registration, reads pulled results, reports to the orchestrator. Never edits code.
Analysts and coders edit disjoint files.

## Communication

Subagents cannot message Manas and do not hold live conversations. Each returns a report to the
orchestrator when its task ends. An agent that needs an ARC run ends its task with an `ARC REQUEST`
block (below). The orchestrator relays it to Manas as a one-line command, and re-launches the agent
once results are pushed.

## Gate before any ARC run (decided 2026-12-22)

1. Analyst writes `docs/prereg/<direction>_<run>.md`: hypotheses, metrics, cave/effect definitions, N and
   why, stopping rule, what counts as robust / assumption-dependent / flip.
2. Coder's code passes local tests.
3. Orchestrator sends Manas the pre-reg summary and the one-line ARC command. Manas approves.
4. Nothing runs on ARC before step 3. A pre-reg is not edited after the run starts; amendments go in a dated addendum.

## ARC request block (what a coder returns)

```
ARC REQUEST
branch: <branch>   commit: <sha>
run id: <direction>-<name>-<n>
command (one line, runs after git pull on the branch): ...
sbatch needs: GPU yes/no, time, mem (defaults in memory arc-workflow)
expected outputs: <paths under gates/results/<dir>/ and outputs/arc/>
logs: the slurm log named bf-<name>-%j.log, committed with the results
after-run push (one line): git add -f environments/belief_feed/outputs/arc environments/belief_feed/gates/results bf-*.log && git commit -m "<run id>" && git pull --rebase && git push
```

Never ask Manas to `git pull` on ARC while jobs run. One-line commands only.

## Git

- Branches: `d1-reference`, `d2-persona`, `d3-caving`. Agents commit on their duo's branch only.
- Results go to the same branch, under `environments/belief_feed/gates/results/<d1|d2|d3>/`.
- Shared files (`NOTES.md`, `CLAUDE.md`): agents do not edit them. The analyst writes a dated section
  draft to `docs/notes_drafts/<direction>_<date>.md`; the orchestrator merges into NOTES.md.
- Coders have full permission (decided 2026-12-22) to pull, commit and push on their duo's branch,
  and to pull results Manas pushes from ARC. No need to ask Manas. Analysts commit and push only their
  own files (`docs/prereg/`, `docs/notes_drafts/`, `agent_logs/<their agent>/`) on the same branch.
- Still reserved: pushing or merging to `main` (orchestrator, after Manas's review), any Prime Intellect
  Hub push, public publishing of blogs or repo changes. Never force-push. Never rewrite another duo's branch.
- On a push conflict: `git pull --rebase` on your own branch and retry; never discard another agent's files.

## Agent work logs (required, decided 2026-12-22)

Every coder and analyst keeps a readable trace of its work, for later reuse (write-ups, debugging, audits).
- Location: `agent_logs/<agent-name>/<YYYY-MM-DD>.md` (one file per day, append during the task).
  Committed with the branch so the traces persist and travel with the code.
- Write the entry as you go, not at the end. Each entry has a time (HH:MM), then:
  - **Doing:** what I am working on and why, one or two lines.
  - **Did:** actions taken: files changed (path), commands run, tests and their outcome.
  - **Found:** what I learned. Coders: bugs, root causes, fixes, what did NOT work. Analysts: numbers with
    file + run id + n, premise breaks, surprises.
  - **Decision / open:** choices made and why; questions for the orchestrator.
- Plain language, no pasted walls of output: quote only the lines that matter and link the file.
- Each task ends with a `## Summary` entry: outcome, files touched, commit sha, open items.
- Failed attempts get logged as carefully as successes.
- `agent_logs/INDEX.md` (orchestrator-owned) lists logs by direction; do not edit it.

## Logging for ARC runs

Every ARC run writes a result JSON, keeps its slurm log, and records: git sha, model, seeds, n, framing,
flags, run id. No result without these. Slurm logs are committed with the results.

## Waves

- Wave 0 (now): V and L in parallel. Manas reviews both. Nothing new runs before this review.
- Wave 1 after review: D1 duo (S1 needs no GPU). D3 coder may build conditions (test-awareness,
  same-length no-pressure control) in parallel, code only, no runs.
- Wave 2: D1 S2; D3 pilot to size N, once L has cleared BASIL and 2608.26511.
- Wave 3: D2, which needs V, S1 and L (Dash et al.).

## Stop-losses

Inherited from `RESEARCH_DIRECTIONS.md`: V mismatch stops everything; L can shrink D1 to a blog post or
downgrade D3 to a replication.

## Report format to Manas

Short and candid. Lead with anything that breaks the premise. Numbers with file, run id and n.
Decisions as numbered options, recommendation first. Fictional-world sentence wherever results appear.
