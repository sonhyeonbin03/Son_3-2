"""공유 Python에서 실행: train/val B0 직접 학습, test는 잠금 유지."""
from pathlib import Path
import argparse

from vt_review.training import DEFAULT_TRAINING, run_training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_TRAINING["seeds"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAINING["max_epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_TRAINING["patience"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAINING["batch_size"])
    parser.add_argument("--threads", type=int, default=DEFAULT_TRAINING["threads"])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-run", type=Path)
    args = parser.parse_args(argv)
    config = {"seeds": args.seeds, "max_epochs": args.epochs, "patience": args.patience,
              "batch_size": args.batch_size, "threads": args.threads}
    result = run_training(args.data_root, Path(__file__).resolve().parent, config,
                          prepare_only=args.prepare_only, resume_run=args.resume_run)
    print(result)


if __name__ == "__main__":
    main()
