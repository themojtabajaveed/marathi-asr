# Reproduction notes for the training notebook

Answers the seven questions the training side asked, in order. Everything here is exact:
paths, ids, revisions, commands.

## 1 and 2. What ships, and what cannot

- `repo-no-audio.tar.gz` (250 KB): `train_lora.py`, `regenerate_testset.py`, everything in
  `eval/`, `data/test/manifest.jsonl`, `data/test/test_speakers.txt`, `data/test/freeze.json`,
  `data/test/FREEZE.md`, `MODEL_CARD.md`, `README.md`, `RESULTS.md` (eval/RESULTS.md), `PLAN.md`.
- The 600 wavs are **138 MB compressed** (159 MB raw) and cannot be sent as an attachment.
  They do not need to be: `regenerate_testset.py` rebuilds them byte for byte from the pinned
  dataset revision and verifies every SHA-256 against the manifest. It was run against a clean
  directory and reported `written: 600, mismatches: 0`.

```
python3 regenerate_testset.py --out /kaggle/working/test --verify
```

If the bytes are still wanted, the 138 MB tar can be split across seven messages; say so and
it will be sent that way.

## 3. How the manifest was built

| Item | Value |
|---|---|
| Dataset | `PharynxAI/IndicVoices-marathi-10000` (Hugging Face) |
| Revision | `d8298736399a168b6e2eea06087a22f5242aad5a` (last modified 2025-09-10) |
| Config / split | `default` / `train`, 3 parquet shards, `data/train-0000{0,1,2}-of-00003.parquet` |
| Upstream | AI4Bharat IndicVoices, CC BY 4.0 (the redistribution card states no licence of its own) |
| Code | `freeze_testset.py`, reproduced exactly by `regenerate_testset.py` |
| Seed | 20261223 |
| Tiers | `read` (scenario Read), `spontaneous` (Extempore), `telephone` (Conversation, 8 kHz G.711 mu-law round trip) |
| Counts | 200 utterances per tier, 600 total; 311 speakers, disjoint across tiers: 139 / 74 / 98 |
| Rules | 2.0-30.0 s, non-empty transcript, at most 3 utterances per speaker |
| Audio written | 16 kHz mono PCM_16 wav, 159 MB |
| Hash | `data/test/freeze.json` holds the manifest SHA-256; each row holds its wav SHA-256 |

## 4. The baseline command, and the like-for-like rule

```
cd eval && python3 run_baseline.py --model small --budget 104
```

Run repeatedly; it resumes from `preds/small.jsonl` and stops cleanly at the budget. That is
exactly what produced the published table (600 rows, one per utterance). Scoring is printed by
the same script at the end of every run.

The fine-tuned row must go through **the same script**, not a new one, with the merged model
converted to CTranslate2:

```
ct2-transformers-converter --model /kaggle/working/merged --output_dir /kaggle/working/ct2 \
    --quantization int8 --copy_files tokenizer.json preprocessor_config.json
cd eval && python3 run_baseline.py --model /kaggle/working/ct2 --tag finetuned --budget 104
```

The decoder settings live in one function, `decode()` in `eval/run_baseline.py`: language forced
to `mr`, beam 1, temperature 0, no VAD, no previous-text conditioning, loop collapse applied
afterwards. If those change, the comparison is void. Change them nowhere else.

## 5. The parquet, and how much audio exists

21 columns: `audio_filepath, text, duration, lang, samples, verbatim, normalized, speaker_id,
scenario, task_name, gender, age_group, job_type, qualification, area, district, state,
occupation, verification_report, unsanitized_verbatim, unsanitized_normalized`.

`audio_filepath` is a Hugging Face `Audio` struct: `{'bytes': <FLAC file bytes>, 'path': None}`,
16 kHz mono, roughly 6.1 s median. Read it with `pyarrow.parquet.read_table(...)` and
`soundfile.read(io.BytesIO(row['bytes']))`.

Local counts, measured on all three shards:

- 10,000 utterances, 1,197 speakers, **19.12 hours** in total
- excluding the 311 frozen test speakers: **13.44 hours** (Extempore 9.46, Conversation 2.65, Read 1.33)

## 6. Fixed in `train_lora.py`, do not touch

- seed `20261223`
- LoRA `r=16`, `alpha=32`, `dropout=0.05`, targets `q_proj` and `v_proj`, bias none
- learning rate `1e-3`, `1` epoch, batch `8`, gradient accumulation `2`, fp16, warmup ratio `0.05`
- `generation_max_length=225`
- test speakers excluded by loading `data/test/test_speakers.txt`, with an assertion that no
  test speaker appears in the training rows
- **ablation arms**: mixed-tier is the default (`--train-scenarios Extempore,Conversation,Read`);
  the read-only arm is `--train-scenarios Read`. Both must be run, because the literature says
  fine-tuning on read speech can make spontaneous audio worse, and that is the question this
  project exists to answer.

## 7. Prediction format the eval script reads

One JSON object per line in `eval/preds/<model><-tag>.jsonl`:

```
{"utt_id": "spontaneous-0000", "tier": "spontaneous", "model": "small",
 "hyp": "<transcript>", "audio_sec": 19.56, "retried": false,
 "avg_logprob": -0.3428, "elapsed_sec": 6.54}
```

`utt_id` must match `manifest.jsonl` exactly. `tier` is used for grouping. `avg_logprob` is the
mean segment log-probability and is what the escalation curve consumes. The scorer recomputes
WER and CER from `hyp` and the manifest's `transcript_raw`, so nothing else is trusted.

## The plain answer on hours

**13.44 hours of trainable Marathi audio are available right now, and that is a pipeline proof,
not a publishable fine-tune.** Reasons, in order of how much they matter:

1. 13.44 hours is below the ~60 hours the plan set as the minimum for a credible fine-tune.
   Whisper LoRA on this little data will move the number, but a reader will reasonably ask
   whether the gain is the method or the four hours of Read speech.
2. The telephone tier is simulated, so even a good result is a channel-simulation result.
3. Published Marathi fine-tunes use far more audio, so a small-sample result cannot claim a
   state-of-the-art comparison; it can only claim a measured delta on a frozen set.

What the run *does* buy, and it is worth running: the pipeline proven end to end (data,
adapter, merge, int8 conversion, frozen-set evaluation, tiered table), the ablation answer
(mixed-tier versus read-only), and a first real number for the escalation curve, which is flat
and useless at the baseline. With the full IndicVoices corpus behind it, the same run becomes
the publishable version; the code and the frozen set do not change.
