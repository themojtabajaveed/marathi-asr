# Plan: local-first Marathi call-audio ASR with a tiered evaluation

The model is not the differentiator; public Marathi Whisper fine-tunes already exist.
The differentiators are the frozen tiered test set, the measured laptop serving path,
the confidence-escalation cost curve, and a Marathi error analysis done by a native reader.

## What "industry level" means here, concretely

1. Compared against the best public baselines (IndicWhisper, IndicConformer, one cloud API),
   never only against the untuned base model.
2. Speaker-disjoint splits, stated in the README, with the split code in the repo and a
   check in CI.
3. Uncertainty on every headline number: bootstrap confidence intervals per tier.
4. A serving path with measured numbers: int8 CPU real-time factor and memory on an 8 GB M1,
   reported separately for 5 s, 30 s and 5 min clips.
5. Failure analysis by slice, plus a named case where the model should not be used.
6. One command reproduces every number; pinned versions; eval runs in CI; model and dataset cards.

## First five milestones, and the number that proves each

| # | Milestone | Proving number |
|---|---|---|
| D1 | Data and licence audit of the Marathi speech pool | Hours and speakers per scenario; licence read at source; go/no-go against a 60 h training target |
| D2 | **Frozen tiered test set before any training** | 600 utterances, 311 speakers, 3 tiers, zero speaker overlap, hashes committed, `verify_freeze.py` fails on any drift - **done, commit a38fe95** |
| D3 | Baseline table: Whisper-small, Whisper-medium, IndicWhisper, IndicConformer, one cloud API | WER/CER per tier per model; the read-to-telephone degradation ratio, reported, not hidden |
| D4 | LoRA fine-tune plus the ablation the literature asks for | Per-tier WER deltas with bootstrap CIs; mixed-tier vs read-only training; beats the best public baseline on spontaneous audio, not only on read |
| D5 | int8 serving, escalation curve, Marathi error analysis | Real-time factor below 1.0 on the laptop at 30 s; the escalation table (at 90% local acceptance, WER on accepted audio, cost per hour of the escalated remainder); 100 errors labelled by him |

## Dependencies

- D1 training target needs the full IndicVoices Marathi corpus (72 parquet shards, about
  35 GB), which is gated on Hugging Face and needs an account token. The open 10,000-utterance
  mirror (about 19 h) is enough to freeze the test set and to run a first baseline, not to train.
- D5's error analysis is Mojtaba's own work and cannot be delegated.
