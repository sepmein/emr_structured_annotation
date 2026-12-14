"""Local mmBERT screening experiment and text-only case inference."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--data-id',default='screened_001')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--merge-october',action='store_true')
    parser.add_argument('--evaluate-joint',action='store_true')
    parser.add_argument('--tasks',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    root = ROOT/'output/second_batch_20261201'
    if args.merge_october:
        from emr_annotation.training_data.merged_cases import prepare_merged
        prepare_merged(root,args.data_id)
        return
    if args.prepare:
        from emr_annotation.training_data.screened_cases import prepare
        prepare(root,args.data_id)
        return
    from training.screened_adapter import train, classify, evaluate_joint
    out = root/'training'/args.run_id
    if args.evaluate_joint:
        evaluate_joint(root/'training_data'/args.data_id,out,root/'evaluation'/args.run_id)
    elif args.tasks:
        if not args.output:
            parser.error('--output required for prediction')
        classify(out,args.tasks,args.output)
    else:
        train(root/'training_data'/args.data_id,out)


if __name__ == '__main__':
    main()
