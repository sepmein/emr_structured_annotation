"""Paired 384/8192-token mmBERT experiments on an existing frozen split."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--initial-checkpoint', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4, choices=[1,2,4,8])
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse completed, hash-verified stages of this same suite')
    parser.add_argument('--retry-long-run-id', help='New stage prefix for retrying an interrupted long arm; preserves the original stage')
    parser.add_argument('--normalize-document-loss',action='store_true')
    parser.add_argument('--balanced-case',action='store_true')
    parser.add_argument('--independent-case-checkpoint',action='store_true')
    args = parser.parse_args()
    from training.long_context_experiment import run_suite
    run_suite(args)


if __name__ == '__main__':
    main()
