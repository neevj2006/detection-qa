"""Run the same pipeline as the Makefile without requiring GNU Make on Windows."""
import argparse
import subprocess
import sys

from src.train import DEFAULT_EPOCHS

STAGES = {
    "data": ["src.data_prep"],
    "train": ["src.train"],
    "detect": ["src.detect"],
    "qa": ["src.qa_rules"],
    "drift": ["src.drift"],
    "boston": ["data.boston311"],
    "test": ["pytest", "-q"],
    "serve": ["uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()
    for stage in args.stages:
        command = [sys.executable, "-m", *STAGES[stage]]
        if stage in ("train", "detect"):
            command.extend(["--device", args.device])
        if stage == "train":
            command.extend(["--epochs", str(args.epochs)])
        subprocess.run(command, check=True)
