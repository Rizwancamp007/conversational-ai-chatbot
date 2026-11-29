"""Lint data/intents.json (or another dataset) before training.

Usage: python scripts/lint_dataset.py [path/to/intents.json]

Runs the dataset check, then the lint (duplicate/conflicting patterns
after normalising, patterns that teach the model nothing, patterns that
sit inside another intent's pattern). Prints every finding and exits 1
when any of them is an error, so `python scripts/retrain.py` can stop
before training on bad data. Warnings are listed but do not fail the run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.dataset import DEFAULT_PATH, load_intents, validate_dataset  # noqa: E402
from chatbot.lint import lint_dataset  # noqa: E402
from chatbot.nlp.preprocess import ensure_nltk_data  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = Path(argv[0]) if argv else DEFAULT_PATH
    ensure_nltk_data()
    try:
        data = load_intents(path)
    except (OSError, ValueError) as exc:
        print(f"Could not read {path}: {exc}")
        return 1

    # Validate without the preprocess step: the lint below is the one that
    # compares patterns after normalising, so passing preprocess here
    # would report the same conflict twice.
    errors, warnings = validate_dataset(data)
    findings = [{"level": "error", "code": "validation", "message": e}
                for e in errors]
    findings += [{"level": "warning", "code": "validation", "message": w}
                 for w in warnings]
    findings += lint_dataset(data)

    for finding in findings:
        print(f"  {finding['level']}: {finding['message']}")
    n_errors = sum(1 for f in findings if f["level"] == "error")
    n_warnings = len(findings) - n_errors
    print(f"{path}: {n_errors} error(s), {n_warnings} warning(s)")
    return 1 if n_errors else 0


if __name__ == "__main__":
    sys.exit(main())
