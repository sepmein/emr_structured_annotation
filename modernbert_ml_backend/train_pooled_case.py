"""Compare frozen 8K mmBERT BOS/mean features using patient-grouped case heads."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir','base-model','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    from training.pooled_case_experiment import run
    run(args)


if __name__=='__main__':main()
