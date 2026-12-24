"""LoRA fine-tune of Whisper-small on Marathi, ready to run on a free GPU notebook.

Not run here: this machine has no GPU and 2 GB of RAM. It is written to be pasted into a
Kaggle notebook (T4 x2) with the frozen test set uploaded as a dataset.

    pip install -q transformers peft datasets accelerate evaluate jiwer
    python train_lora.py --data /kaggle/input/indicvoices-marathi --out /kaggle/working/run1

What it guarantees, and why each guard exists:
- the frozen test speakers are excluded from training, read from data/test/test_speakers.txt
- the evaluation runs on the frozen manifest only, never on a re-split
- the read-only vs mixed-tier ablation is a flag, because the literature says fine-tuning on
  read speech can make spontaneous audio worse
"""
import argparse, json, os, random
import numpy as np

def load_manifest(path):
    return [json.loads(l) for l in open(path)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='directory of IndicVoices Marathi parquet shards')
    ap.add_argument('--test', default='data/test/manifest.jsonl')
    ap.add_argument('--exclude-speakers', default='data/test/test_speakers.txt')
    ap.add_argument('--train-scenarios', default='Extempore,Conversation,Read',
                    help='comma list; use Read alone for the read-only ablation arm')
    ap.add_argument('--out', default='run')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--seed', type=int, default=20261223)
    a = ap.parse_args()

    import torch
    from datasets import Dataset, Audio
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              WhisperFeatureExtractor, WhisperTokenizer, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)
    from peft import LoraConfig, get_peft_model

    excluded = {l.strip() for l in open(a.exclude_speakers) if l.strip()}
    scenarios = {s.strip() for s in a.train_scenarios.split(',')}
    test = load_manifest(a.test)
    test_ids = {m['utt_id'] for m in test}

    # --- training rows: everything in the corpus except the frozen test speakers ---
    import glob, pyarrow.parquet as pq
    rows = []
    for shard in sorted(glob.glob(os.path.join(a.data, '**', '*.parquet'), recursive=True)):
        t = pq.read_table(shard, columns=['audio_filepath', 'text', 'scenario', 'speaker_id'])
        d = t.to_pydict()
        for i in range(t.num_rows):
            if d['speaker_id'][i] in excluded:
                continue
            if d['scenario'][i] not in scenarios:
                continue
            if not (d['text'][i] or '').strip():
                continue
            rows.append({'audio': d['audio_filepath'][i], 'text': d['text'][i],
                         'speaker_id': d['speaker_id'][i]})
    assert not ({r['speaker_id'] for r in rows} & excluded), 'test speaker leaked into training'
    print('training utterances', len(rows), 'speakers', len({r['speaker_id'] for r in rows}))

    proc = WhisperProcessor.from_pretrained('openai/whisper-small', language='Marathi', task='transcribe')
    fe = WhisperFeatureExtractor.from_pretrained('openai/whisper-small')
    tok = WhisperTokenizer.from_pretrained('openai/whisper-small', language='Marathi', task='transcribe')

    ds = Dataset.from_list(rows).cast_column('audio', Audio(sampling_rate=16000))

    def prep(b):
        audio = b['audio']['array']
        b['input_features'] = fe(audio, sampling_rate=16000).input_features[0]
        b['labels'] = tok(b['text']).input_ids
        return b

    ds = ds.map(prep, remove_columns=ds.column_names, num_proc=2)

    model = WhisperForConditionalGeneration.from_pretrained('openai/whisper-small')
    model.config.forced_decoder_ids = None
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r * 2, target_modules=['q_proj', 'v_proj'],
                     lora_dropout=0.05, bias='none')
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = Seq2SeqTrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.batch, gradient_accumulation_steps=2,
        learning_rate=a.lr, num_train_epochs=a.epochs, warmup_ratio=0.05, fp16=True,
        logging_steps=25, save_strategy='epoch', report_to='none', seed=a.seed,
        predict_with_generate=True, generation_max_length=225, remove_unused_columns=False)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds,
                             data_collator=lambda f: {
                                 'input_features': torch.stack([torch.tensor(x['input_features']) for x in f]),
                                 'labels': torch.nn.utils.rnn.pad_sequence(
                                     [torch.tensor(x['labels']) for x in f], batch_first=True, padding_value=-100)})
    trainer.train()
    model.save_pretrained(a.out)
    print('saved adapter to', a.out)
    print('next: python eval/run_baseline.py with the adapter, then compare against the frozen table')

if __name__ == '__main__':
    main()
