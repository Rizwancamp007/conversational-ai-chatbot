"""Lint the training dataset for issues the validator does not catch.

The validator (chatbot/dataset.py) checks the shape of the data: tags,
pattern counts, slots, prompts. The lint looks at what the model actually
sees — each pattern after preprocessing — and flags:

- a pattern with no words left after preprocessing (an error: it teaches
  the model nothing),
- the same pattern in two intents after normalising (an error: the model
  cannot tell those intents apart),
- the same pattern twice in one intent under different spellings, e.g.
  "salam" and "aoa" (a warning: the second adds no new signal),
- a pattern fully contained in another intent's pattern, e.g. "test kab
  hai" inside "scholarship test kab hai" (a warning: the two may be
  confused).

Findings are dicts: {"level": "error" | "warning", "code": ..., "message": ...}.
"""

from chatbot.nlp.preprocess import preprocess_to_string


def lint_dataset(data, preprocess=None):
    """Return the lint findings for a loaded dataset dict."""
    preprocess = preprocess or preprocess_to_string
    if not isinstance(data, dict) or not isinstance(data.get("intents"), list):
        return [{"level": "error", "code": "bad_dataset",
                 "message": "dataset must be an object with an 'intents' list"}]

    findings = []
    seen = {}  # preprocessed text -> (tag, raw pattern)
    items = []  # (tag, raw pattern, preprocessed text)
    for intent in data["intents"]:
        if not isinstance(intent, dict):
            continue
        tag = intent.get("tag", "?")
        for raw in intent.get("patterns", []) or []:
            if not isinstance(raw, str) or not raw.strip():
                continue
            clean = preprocess(raw)
            if not clean:
                findings.append({
                    "level": "error", "code": "empty_pattern",
                    "message": f"'{tag}': pattern {raw!r} has no words "
                               f"left after preprocessing"})
                continue
            if clean in seen:
                other_tag, other_raw = seen[clean]
                if other_tag == tag:
                    findings.append({
                        "level": "warning", "code": "duplicate_pattern",
                        "message": f"'{tag}': {raw!r} is the same as "
                                   f"{other_raw!r} after normalising — it "
                                   f"adds no new training signal"})
                else:
                    findings.append({
                        "level": "error", "code": "conflicting_pattern",
                        "message": f"{raw!r} in '{tag}' is the same as "
                                   f"{other_raw!r} in '{other_tag}' after "
                                   f"normalising — the model cannot tell "
                                   f"them apart"})
            else:
                seen[clean] = (tag, raw)
            items.append((tag, raw, clean))

    # A short pattern sitting whole inside another intent's longer pattern
    # is easy for the model to mix up ("test kab hai" vs the scholarship
    # test question). One warning per pattern, at most.
    for tag, raw, clean in items:
        if len(clean.split()) < 2:
            continue
        needle = f" {clean} "
        for other_tag, other_raw, other_clean in items:
            if other_tag == tag or clean == other_clean:
                continue
            if needle in f" {other_clean} ":
                findings.append({
                    "level": "warning", "code": "contained_pattern",
                    "message": f"'{tag}': {raw!r} is inside {other_raw!r} "
                               f"in '{other_tag}' — the two may be confused"})
                break
    return findings
