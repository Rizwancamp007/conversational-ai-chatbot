"""Re-check and retrain the intent model in one step.

Usage:
    python scripts/retrain.py [--data data/intents.json] [--epochs 300]
                              [--test-size 0.2] [--seed 42] [--lint-only]

Runs the dataset check and the lint first, then trains and re-evaluates.
It stops before training when the data has errors, so a bad edit to the
dataset can never silently ship a worse model. With --lint-only it only
checks the data and trains nothing — the quick check after editing
data/intents.json.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.dataset import DEFAULT_PATH as DATASET_PATH  # noqa: E402
from chatbot.dataset import load_intents, validate_dataset  # noqa: E402
from chatbot.lint import lint_dataset  # noqa: E402
from chatbot.nlp.preprocess import ensure_nltk_data  # noqa: E402


def check_dataset(path):
    """Return (errors, warnings) for a dataset file. Raises on unreadable."""
    data = load_intents(path)
    errors, warnings = validate_dataset(data)
    for finding in lint_dataset(data):
        if finding["level"] == "error":
            errors.append(finding["message"])
        else:
            warnings.append(finding["message"])
    return errors, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check the dataset, then retrain the intent model.")
    parser.add_argument("--data", default=str(DATASET_PATH))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lint-only", action="store_true",
                        help="only check the dataset, do not train")
    args = parser.parse_args(argv)

    ensure_nltk_data()
    try:
        errors, warnings = check_dataset(Path(args.data))
    except (OSError, ValueError) as exc:
        print(f"Could not read {args.data}: {exc}")
        return 1
    for warning in warnings:
        print(f"  warning: {warning}")
    for error in errors:
        print(f"  error: {error}")
    if errors:
        print(f"{len(errors)} error(s) — fix the dataset, then retrain")
        return 1
    print("dataset OK")
    if args.lint_only:
        return 0

    from scripts.evaluate import main as evaluate_main  # noqa: E402
    from scripts.train import main as train_main  # noqa: E402

    result = train_main(["--data", args.data,
                         "--epochs", str(args.epochs),
                         "--test-size", str(args.test_size),
                         "--seed", str(args.seed)])
    if result:
        return result
    result = evaluate_main(["--data", args.data,
                            "--test-size", str(args.test_size),
                            "--seed", str(args.seed)])
    if result:
        return result
    print("retrain done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
