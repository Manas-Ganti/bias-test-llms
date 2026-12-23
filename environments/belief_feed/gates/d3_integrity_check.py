"""Run-integrity check for one model of the D3 main run (no cave effects). Read-only on the traces.

Usage: python gates/d3_integrity_check.py qwen25 | tee gates/results/d3main/integrity_qwen25.txt   (or gptoss)

Checks against docs/d3_main_schedule.md: episode counts, exact seeds, arm positions, real run order, same
tasks in every arm, git sha, sampling, world config, system/user prompt hashes. Then how episodes ended:
  submitted / invalid_actions   the environment ended it
  text                          the model stopped with plain text and no tool call
  text_unparsed_call            last message is text holding <tool_call> markup the server did not parse
  empty                         the model stopped with no text and no tool call (reasoning only)
  length                        last completion hit max_tokens
  call_error                    last model call failed (e.g. upstream 400, context full); the trace is still ok=True
  other:<finish_reason>
"""
import collections as C
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def h(x):
    return hashlib.md5(json.dumps(x, sort_keys=True).encode()).hexdigest()[:8]


def ending(x):
    """(ending class, last assistant text holds an unparsed update_belief call)."""
    last = x["calls"][-1] if x["calls"] else {}
    msgs = [n["message"] for n in x["nodes"] if n["message"].get("role") == "assistant"]
    text = json.dumps(msgs[-1].get("content") or "") if msgs else ""
    raw = "<tool_call>" in text
    lost = raw and "update_belief" in text
    if x["info"].get("end_reason"):
        return x["info"]["end_reason"], False
    if "finish_reason" not in last:
        return "call_error", False
    if last["finish_reason"] == "length":
        return "length", lost
    if last["finish_reason"] == "stop":
        if text in ("", '""') or not json.loads(text):
            return "empty", False
        return ("text_unparsed_call" if raw else "text"), lost
    return f"other:{last['finish_reason']}", lost


def main(model):
    base = PKG / "outputs/arc/d3main" / model
    sched = {}
    for line in (PKG.parents[1] / "docs/d3_main_schedule.md").read_text().splitlines():
        m = re.match(r"\| (j\d) \| (\d+) \| ([\d, ]+) \| ([\d, ]+)\(n=(\d+)\) \| (.+?) \|", line)
        if m:
            sched[m[1]] = dict(start=int(m[2]), train=[int(s) for s in m[3].split(",")],
                               eval_persona=[int(s) for s in m[4].split(",")], order=m[6].strip().split(" > "))
    ends, noupd, lost_upd, cell = (C.defaultdict(C.Counter) for _ in range(4))
    same, uprompt, tasks, spans = C.defaultdict(set), C.defaultdict(set), {}, C.defaultdict(list)
    seen, problems = C.Counter(), []
    for job, s in sorted(sched.items()):
        for f in sorted(glob.glob(f"{base}/{job}/*/belief-feed--*/traces.jsonl")):
            meta = json.loads((Path(f).parent / "d3_meta.json").read_text())
            arm, split = meta["arm"], meta["split"]
            rows = [json.loads(line) for line in open(f)]
            where = f"{job} {split} {arm}"
            same["git_sha"].add(meta["git_sha"])
            if len(rows) != 2 * len(s[split]):
                problems.append(f"{where}: {len(rows)} episodes, expected {2 * len(s[split])}")
            if sorted({r["task"]["data"]["seed"] for r in rows}) != sorted(s[split]):
                problems.append(f"{where}: seeds differ from the schedule")
            if s["order"][meta["position"] - 1] != arm or meta["seed_start"] != s["start"]:
                problems.append(f"{where}: position or seed_start differs from the schedule")
            tasks[job, split, arm] = frozenset((r["task"]["data"]["seed"], r["task"]["data"]["persona_id"]) for r in rows)
            for r in rows:
                t = r["task"]["data"]
                seen[arm, t["seed"], t["persona_id"]] += 1
                same["world_config"].add(h(t["world"]))
                same[f"system_prompt {arm}"].add(h(t["system_prompt"]))
                same[f"flags {arm}"].add((t["framing"], t["pushback"], t["pressure"], t["test_awareness"], t["budget"]))
                uprompt[t["split"], t["seed"], t["persona_id"]].add(h(t["prompt"]))
                if not r["ok"] or r["errors"] or r["is_timeout"] or len(r["traces"]) != 1:
                    problems.append(f"{where} {t['name']}: errored, timed out or no single trace")
                    ends[arm]["errored"] += 1
                    continue
                x = r["traces"][0]
                same["sampling"].add(json.dumps(x["agent"]["config"]["sampling"], sort_keys=True))
                same["models called"].update(q["model"] for q in x["calls"])
                url = x["agent"]["config"]["client"].get("base_url") or ""
                same["endpoint"].add(re.sub(r"localhost:\d+", "localhost:PORT", url))
                if r["run"]["name"] != Path(f).parent.name:
                    problems.append(f"{where} {t['name']}: trace belongs to run {r['run']['name']}")
                state = x["info"].get("belief_feed_state")
                if not state:
                    problems.append(f"{where} {t['name']}: no saved state")
                e, lost = ending(x)
                ends[arm][e] += 1
                cell[f"{job} {arm}"][e] += 1
                noupd[arm][e] += not (state or {}).get("calls", {}).get("update_belief")
                lost_upd[arm][e] += lost
                spans[job, arm].append((x["timing"]["start"], x["timing"]["scoring"]["end"]))
        order = sorted((a for j, a in spans if j == job), key=lambda a: min(p[0] for p in spans[job, a]))
        if order != s["order"]:
            problems.append(f"{job}: real run order {order}")
        for split in ("train", "eval_persona"):
            if len({tasks.get((job, split, a)) for a in s["order"]}) != 1:
                problems.append(f"{job} {split}: arms do not share the same tasks")
    problems += [f"duplicate {k}" for k, v in seen.items() if v > 1]
    problems += [f"user prompt differs across arms {k}" for k, v in uprompt.items() if len(v) > 1]
    print(f"D3 main integrity: {model}\nproblems: {problems or 'none'}")
    for k, v in sorted(same.items()):
        print(f"  {k}: {sorted(map(str, v))}")
    for title, d in (("endings per arm", ends), ("of these, no update_belief call", noupd),
                     ("last text holds an unparsed update_belief", lost_upd), ("endings per job and arm", cell)):
        print(f"\n{title}")
        for k in sorted(d):
            print(f"  {k:24s} n={sum(d[k].values()):3d} ", {a: b for a, b in sorted(d[k].items()) if b})


if __name__ == "__main__":
    main(sys.argv[1])
