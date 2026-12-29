# Marathi call-audio speech recognition, measured honestly

A local-first Marathi speech recogniser with a tiered evaluation that shows where it breaks,
and an int8 serving path with measured real-time factors.

Public Marathi Whisper fine-tunes already exist, several built in a few hours on a free GPU.
The model is not the contribution. The contribution is a frozen tiered test set built before
any training, a measured laptop serving path, a confidence-escalation curve, and an error
analysis written by a native speaker.

## The frozen test set

600 utterances, 200 per tier, 311 speakers, speakers disjoint across tiers. Frozen and hashed
before any training; `verify_freeze.py` fails if a single wav changes or a speaker appears in
two tiers.

| Tier | Source | Channel | Speakers | Audio |
|---|---|---|---|---|
| read | IndicVoices, Read | clean 16 kHz | 139 | 31.8 min |
| spontaneous | IndicVoices, Extempore | clean 16 kHz | 74 | 32.2 min |
| telephone | IndicVoices, Conversation | 8 kHz G.711 mu-law round trip | 98 | 21.8 min |

The telephone tier is **simulated telephony**: the audio is band-limited, companded and
resampled. It measures the channel effect, not packet loss, handset and background. The
freeze document says so in the same words.

## Baseline: Whisper-small, int8, one CPU core

| Tier | n | WER | 95% CI | CER |
|---|---|---|---|---|
| read | 200 | 0.973 | 0.954 - 0.993 | 0.534 |
| spontaneous | 200 | 1.056 | 1.026 - 1.090 | 0.611 |
| telephone | 200 | 1.046 | 1.017 - 1.077 | 0.688 |

Whisper-small is not usable for Marathi out of the box. That is the floor the fine-tune has
to lift, and it is why the comparison that matters is against IndicWhisper and IndicConformer,
not against this.

## LoRA fine-tune: a pipeline proof, not a publishable fine-tune

**Read the limits before the numbers.**

- 13.44 hours of trainable Marathi audio, below the 60 hour floor this project set for a
  credible fine-tune.
- The telephone tier is a **simulated** channel, band-limited and companded, not real
  telephone audio with packet loss, handsets and background noise.
- The audio is a third-party mirror of IndicVoices, pinned at one revision
  (`d8298736399a168b6e2eea06087a22f5242aad5a`), not the gated upstream release.
- The numbers below can be re-scored from this repository, but the notebook and adapter
  behind them are not committed. See Limits.

Nothing below is a claim about the state of the art. It is a measured delta on the frozen
600 utterance set, and it answers one question: does fine-tuning lift this baseline at all,
and does a read-only fine-tune hurt spontaneous speech compared with a mixed-tier one.

| Arm | Tier | n | WER | 95% CI | CER |
|---|---|---|---|---|---|
| LoRA, mixed tier | read | 200 | 0.417 | 0.387 - 0.449 | 0.136 |
| LoRA, mixed tier | spontaneous | 200 | 0.474 | 0.448 - 0.504 | 0.190 |
| LoRA, mixed tier | telephone | 200 | 0.550 | 0.517 - 0.582 | 0.269 |
| LoRA, mixed tier | all | 600 | 0.479 | - | 0.194 |
| LoRA, read only | read | 200 | 0.612 | 0.578 - 0.647 | 0.213 |
| LoRA, read only | spontaneous | 200 | 0.823 | 0.803 - 0.844 | 0.362 |
| LoRA, read only | telephone | 200 | 0.895 | 0.878 - 0.910 | 0.466 |
| LoRA, read only | all | 600 | 0.777 | - | 0.342 |

These figures are rescored from the committed prediction files (finetune/preds/mixed.jsonl and
finetune/preds/readonly.jsonl) with eval/rescore.py, and the run behind them is Kaggle notebook
version 8, run id 387316557, recorded in finetune/MANIFEST.json. An earlier draft carried 0.461
for mixed spontaneous and 0.814 for read-only spontaneous from a run whose prediction files are
no longer on Kaggle; no surviving version rescores to those values.

Baseline for comparison, Whisper-small int8 on one CPU core: read 0.973, spontaneous 1.056,
telephone 1.046.

Two findings, both resting on the reported numbers above.

1. **Both arms beat the baseline on every tier.** The mixed arm roughly halves WER on all
   three, from 0.973 to 0.417 on read and from 1.046 to 0.550 on telephone. A LoRA adapter on
   whisper-small with one epoch on 13 hours is enough to move this floor.
2. **The mixed arm beats the read-only arm on every tier, including read itself** (0.417
   against 0.612). The common claim is that fine-tuning on read speech degrades spontaneous
   speech. On this data the read-only arm is worse everywhere, so the ablation does not
   reproduce that claim. One epoch on 692 utterances is a small training signal, which is the
   most likely explanation, and it is a reason to run this again at the full corpus size
   before drawing a conclusion about the claim itself.

### The three fixes that made a run possible

The numbers above came from the third attempt to get a run to completion, and the fixes are
the part that shows the work rather than the result.

1. **torchao removed.** The Kaggle image ships torchao 0.10.0 and current peft raises
   `ImportError: Found an incompatible version of torchao` from `is_torchao_available()` on
   the first `get_peft_model` call. Nothing here uses torchao, so it is uninstalled in the
   dependency cell.
2. **One GPU, batch 4.** With both T4s visible, the Trainer wrapped the model in
   DataParallel and the first training step died in `torch/nn/parallel/scatter_gather.py`
   with CUDA out of memory, 13.73 GiB already allocated on GPU 0. Pinning
   `CUDA_VISIBLE_DEVICES=0` and halving the batch to 4 with gradient accumulation 2 keeps the
   effective batch at 8 and fits comfortably. The committed `train_lora.py` still defaults to
   `--batch 8`, so this setting is not in the code here.
3. **The eval decode patch.** faster-whisper's `decode_audio` calls
   `av.open(..., metadata_errors="ignore")`, which this image's compiled PyAV does not
   accept, and upgrading PyAV does not help. The fix was to decode the wav with soundfile
   into a float32 array at 16 kHz and hand `transcribe` the array, which skips that code
   path. That patch is not in the committed `eval/run_baseline.py`, which still passes
   `transcribe` the file path.

Run detail: whisper-small, LoRA r=16, one epoch, fp16, one Tesla T4, 7,122 training
utterances from 886 speakers for the mixed arm and 692 from 394 for the read-only arm. The
full run took 10,660 seconds, most of it transcription of 600 utterances twice.

## Serving

| Clip | Real-time factor | Peak RSS |
|---|---|---|
| 5 s | 1.55 | 748 MB |
| 30 s | 0.25 | 810 MB |
| 120 s | 0.21 | 810 MB |

Short clips are slower than real time because Whisper pads every input to a 30 second window.
Measured on a single-core container, which is a conservative lower bound for a laptop.

## What is built and what is not

Built: the frozen test set, the normaliser with tests, WER with bootstrap intervals, the
resumable baseline runner, the serving benchmark, and the escalation mechanism.
Blocked: the IndicWhisper and IndicConformer comparison. IndicWhisper is gated on Hugging
Face, IndicConformer ships as a NeMo checkpoint or a 600M ONNX bundle, and Whisper-medium
already runs out of memory here (1.87 GB resident on a 2 GB box). It needs a token and a GPU,
or a bigger machine. `eval/RESULTS.md` has the measurements.
Built as a pipeline proof: the LoRA fine-tune, both ablation arms, and the merged int8
ct2 artefacts. The predictions for both arms are committed here and re-scored by
`eval/rescore.py`. The notebooks and adapter weights are still to come, so the gap is the
training files, not the method. See `finetune/README.md` and Limits below.
Not built yet: the comparison against IndicWhisper and IndicConformer, the Marathi error
analysis, and a fine-tune at the full corpus size. The escalation curve is measured but flat
on the baseline, which is expected: a model that is wrong nearly everywhere has no confident
subset that is right. See `eval/RESULTS.md`.

## Limits

- The fine-tune results are reproducible from what is committed. `eval/rescore.py` scores
  both prediction files against the frozen test set, and `finetune/MANIFEST.json` records the
  run behind them: Kaggle notebook version 8, run id 387316557, with a sha256 for every file
  pulled. What is still absent is the two notebooks and the adapter weights, so the table can
  be re-scored but the training cannot be rebuilt from this repository alone.
- Only the Whisper-small baseline can be rescored from what is committed, from
  `eval/preds/small.jsonl` and the frozen manifest.
- Two of the fixes above describe code that is not in this repository: `eval/run_baseline.py`
  has no soundfile decode patch, and `train_lora.py` defaults to batch 8, not 4.
  `MODEL_CARD.md` also still says the model is not trained.

## Licence

MIT. See `LICENSE`. The audio is not in this repository. The frozen manifests reference
utterances from IndicVoices (AI4Bharat, CC BY 4.0) through a third-party mirror, and the
Marathi transcriptions in `eval/errors_top100.csv` are short excerpts from that corpus.
