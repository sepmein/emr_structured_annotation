"""Benchmark the currently selected resident pipeline; model imports are lazy."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model-dir', 'input', 'verify-input', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=3)
    args = parser.parse_args()
    from training.error_driven_benchmark import run
    run(args)


if __name__ == '__main__':
    main()
