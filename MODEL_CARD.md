# Model card: Marathi call-audio ASR (planned)

Status: **trained on 13.44 hours, re-scored from the committed prediction files, with the
notebooks and adapter weights still to come.** `finetune/preds/` holds both arms' predictions,
`finetune/MANIFEST.json` records the run behind them, and `eval/rescore.py` is the command that
checks them. The card below was written before training so the claims could not drift after it,
and it is updated here rather than rewritten.

## What it is meant to be

A LoRA adapter on Whisper-small, fine-tuned on spontaneous Marathi speech, evaluated on a
frozen tiered test set, served at int8 on CPU.

## Intended use

Transcribing Marathi speech locally, where sending audio to a cloud API is unacceptable on
cost or privacy grounds. Not for legal, medical or any high-stakes transcription without a
human check: the error rates below are measured, not estimated, and they are large.

## Evaluation

Frozen test set: 600 utterances, 311 speakers, speakers disjoint from training, three tiers
(read, spontaneous, simulated telephone). Baseline, Whisper-small int8 with no fine-tuning:

| Tier | WER | 95% CI |
|---|---|---|
| read | 0.973 | 0.954 - 0.993 |
| spontaneous | 1.056 | 1.026 - 1.090 |
| telephone (simulated) | 1.046 | 1.017 - 1.077 |

The fine-tuned row is empty on purpose: it will be filled from the frozen manifest, with the
same normaliser and the same scoring script as the baseline, or it will not be published.

## Limitations

- Telephone tier is simulated (8 kHz G.711 mu-law round trip), not real telephone audio.
- The corpus is a sample of IndicVoices; speaker diversity is Indian-Marathi, largely
  read and extempore, with conversation from a smaller set of districts.
- Code-switching to Hindi or English is present in the corpus but is not evaluated separately.
- No punctuation restoration, no diarisation.

## Training data

IndicVoices (AI4Bharat, CC BY 4.0). The frozen test speakers are excluded from training and a
test asserts it.
