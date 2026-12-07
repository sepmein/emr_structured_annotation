"""Reload a pooled mmBERT case classifier; only task_id and text enter inference."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','tasks','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output file')
    import joblib
    import torch
    from transformers import AutoModel,AutoTokenizer
    from training.pooled_case_experiment import encode_rows,features
    from training.small_case_experiment import probabilities,serial
    from emr_annotation.training_data.schema_multitask import sha256
    cfg=json.loads((args.checkpoint/'model_config.json').read_text('utf-8'))
    receipt=json.loads((args.checkpoint/'experiment_receipt.json').read_text('utf-8'))
    if sha256(args.checkpoint/'case_head.joblib')!=cfg['checkpoint_sha256']:raise ValueError('Changed classifier weights')
    for name,expected in receipt['base_model_files'].items():
        if sha256(Path(cfg['base_model'])/name)!=expected:raise ValueError('Changed pretrained encoder/tokenizer')
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder=AutoModel.from_pretrained(cfg['base_model'],local_files_only=True).to(device).eval()
    tokenizer=AutoTokenizer.from_pretrained(cfg['base_model'],local_files_only=True)
    rows=[dict(task_id=r['task_id'],text=r['text']) for r in json.loads(args.tasks.read_text('utf-8-sig'))]
    embedded,timings=encode_rows(rows,encoder,tokenizer,device)
    probs=probabilities(joblib.load(args.checkpoint/'case_head.joblib'),features(embedded,rows,cfg['selected']['kind']),cfg['schema']['fields']['case_decision']['options'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(predictions=serial(rows,probs,cfg['schema']['fields']['case_decision']['options']),
        timings=timings,input_contract='task_id_and_text_only'),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
