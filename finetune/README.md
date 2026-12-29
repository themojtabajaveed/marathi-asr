# Fine-tune artefacts: what must land here, and how it is rescored

The fine-tune numbers in the top-level README are re-scored from the prediction files committed
here, with the notebooks and adapter weights still to come. This directory is where they belong.

## What is needed, exactly

```
finetune/
  run-mixed.ipynb          the Kaggle notebook for the mixed arm, as run
  run-readonly.ipynb       the notebook for the read-only arm, as run
  preds/mixed.jsonl        predictions for all 600 frozen utterances, mixed arm
  preds/readonly.jsonl     predictions for all 600 frozen utterances, read-only arm
  adapter-mixed/           the saved LoRA adapter (config + safetensors)
  adapter-readonly/
  MANIFEST.json            sha256 of every file above, the Kaggle version id, the run duration
```

Prediction format, identical to `eval/preds/small.jsonl`: one JSON object per line with
`utt_id`, `tier`, `model`, `hyp`, `audio_sec`, `retried`, `avg_logprob`, `elapsed_sec`.
`utt_id` must match `data/test/manifest.jsonl` exactly.

## How it is rescored

```
python3 eval/rescore.py --preds finetune/preds/mixed.jsonl --markdown
python3 eval/rescore.py --preds finetune/preds/readonly.jsonl --markdown
```

`rescore.py` refuses a partial file (it exits non-zero unless all 600 utterances are covered
exactly once), then reports WER and CER per tier with bootstrap intervals using the same
normaliser and scorer as the baseline. Reproducing the published table with it is the test
that the numbers are real.

Check the harness itself first, on the baseline, which should come back at read 0.973,
spontaneous 1.056, telephone 1.046, all 1.026:

```
python3 eval/rescore.py --preds eval/preds/small.jsonl --markdown
```

## What is still missing after this directory is filled

- The adapter is not published as weights; a hash plus the notebook is enough to rebuild it,
  and the repository stays small.
- The IndicWhisper and IndicConformer comparison is still blocked on a Hugging Face token and
  a GPU.
- The Marathi error analysis still needs a native reader; `eval/errors_top100.csv` and
  `eval/review.html` are the sheet for it.
