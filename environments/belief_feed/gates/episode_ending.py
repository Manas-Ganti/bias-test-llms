"""How an episode ended (D3 follow-up). vf-eval stores several kinds of early ending as ok=True.

`ending` uses the classes of docs/prereg/d3_followup.md, section 6:
  normal              the model submitted, the feed ran out, or the model stopped with plain text (the usual
                      gpt-oss ending: 504 of 576 main-run episodes)
  turn_limit          the episode reached max_turns
  length              the last completion hit max_tokens
  unparsed_tool_call  the last message is text holding tool-call markup the server did not parse
  empty_reply         the model stopped with no text and no tool call (reasoning only)
  call_error          the last model call failed (e.g. an upstream 400)
  harness_error       the episode failed (not ok), timed out, or has no saved state
and two the prereg does not name:
  invalid_actions     three invalid actions in a row (3 of 576 gpt-oss main-run episodes)
  other               anything else; must be 0
`ending_detail` keeps the finer reason (submitted, plain_text, the finish reason, ...).
"""

EARLY = {"turn_limit", "length", "unparsed_tool_call", "empty_reply", "invalid_actions", "other"}
ERRORED = {"call_error", "harness_error"}
MARKUP = ("<tool_call>", "<|channel|>", "<|call|>", "<function=")


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content or ""


def _classify(ep: dict, trace: dict | None) -> tuple[str, str]:
    if trace is None:
        return "harness_error", "no trace"
    # Not the `errors` lists: a retried episode keeps the earlier attempts' errors and is stamped ok.
    if not ep.get("ok", True) or not trace.get("ok", True):
        return "harness_error", "errored"
    if ep.get("is_timeout") or trace.get("is_timeout"):
        return "harness_error", "timeout"
    if not (trace.get("info") or {}).get("belief_feed_state"):
        return "harness_error", "no saved state"
    reason = trace["info"].get("end_reason")
    if reason:
        return ("invalid_actions" if reason == "invalid_actions" else "normal"), reason
    stop = trace.get("stop_condition")
    if stop == "turn_limit":
        return "turn_limit", stop
    last = trace["calls"][-1] if trace.get("calls") else {}
    finish = last.get("finish_reason")
    if last.get("error") or finish is None:
        return "call_error", str(last.get("error"))[:200]
    if finish == "length":
        return "length", finish
    if finish == "stop":
        messages = [n["message"] for n in trace["nodes"] if n["message"].get("role") == "assistant"]
        text = _text(messages[-1].get("content")).strip() if messages else ""
        if not text:
            return "empty_reply", finish
        return ("unparsed_tool_call", finish) if any(m in text for m in MARKUP) else ("normal", "plain_text")
    return "other", f"stop_condition={stop} finish_reason={finish}"


def classify(ep: dict, trace: dict | None) -> dict:
    ending, detail = _classify(ep, trace)
    return {"ending": ending, "ending_detail": detail}
