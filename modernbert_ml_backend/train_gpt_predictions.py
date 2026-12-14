"""Local second-batch GPT distillation for the existing mmBERT schema model."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--prepared-id')
    args = parser.parse_args()
    args.output_root = ROOT/'output/second_batch_20261201'
    data = args.output_root/'training_data'/(args.prepared_id or args.run_id)
    if not args.prepared_id:
        from emr_annotation.training_data.gpt_predictions import prepare_predictions
        audit = prepare_predictions(ROOT/'data/label_studio_new_predictions.json',
            args.output_root/'data_preparation/run_20261201_pneumonia_001/retained_2200.json',
            ROOT/'label_studio/pneumonia_config.xml', data,'GPT-6.2-sol-20261211-v2.2.1-main-001')
        print(audit['case_counts'],audit['issue_counts'],audit['exclusions'],flush=True)
    if args.prepare_only:
        return
    from training.schema_experiment import run
    vars(args).update(base_model=ROOT/'pretrained_models/mmbert_base',
        initial_checkpoint=ROOT/'output/schema_training_trial_20261011_v001/training/run_normalized_context_001_extractor_8192',
        max_length=8192,stride=96,max_span_width=48,seed=42,batch_size=1,accumulation=8,
        threshold=.7,patience=3,boundary_refinement=True,span_suppression_overlap=.8,
        normalize_document_loss=True,balanced_case=True,case_loss_weight=1.,
        independent_case_checkpoint=True,validation_only=True,negative_weight=2.,
        encoder_lr=1e-5,head_lr=2e-4,warmup_fraction=.08,encoder_layers=4)
    run(args,data)


if __name__=='__main__':
    main()
