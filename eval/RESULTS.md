# Baseline results

Model: Whisper-small via faster-whisper, int8, 1 CPU thread, language forced to Marathi,
beam 1, temperature 0, no VAD, no previous-text conditioning. Decoder loops are collapsed
by a fixed post-process (a 2-20 character unit repeated 3 or more times, and single words
repeated 3 or more times) applied identically to every model, so comparisons stay fair.
29.3% of outputs needed that collapse.

## Tiered table, frozen test set

| Tier | n | WER | 95% CI | CER |
|---|---|---|---|---|
| read | 200 | 0.973 | 0.954 - 0.993 | 0.534 |
| spontaneous | 200 | 1.056 | 1.026 - 1.090 | 0.611 |
| telephone (simulated) | 200 | 1.046 | 1.017 - 1.077 | 0.688 |

## What this says

Whisper-small is not usable for Marathi out of the box. Word error near 1.0 means the
output is roughly as long as the reference and about as wrong as it is long; character
error of 0.53 to 0.72 says the same thing at a finer grain. This is consistent with what
is published about Whisper-small on low-resource languages, and it is why the fine-tune
has to be compared against IndicWhisper and IndicConformer rather than against this.

Two honest limits on the numbers above:

1. The read-to-telephone degradation ratio is not measurable yet. With the baseline at the
   ceiling (WER > 1 on every tier) a ratio between tiers says nothing about the channel
   effect; that comparison only becomes meaningful once a model scores in the 0.1 to 0.4
   range. The literature's 11.6% to 41.7% degradation is the number to reproduce, and this
   baseline cannot reproduce it.
2. The full set is now complete: 600 utterances, 200 per tier, all scored. The all-tier
   WER is 1.026.

## Serving benchmark (int8, one CPU core)

Clips built by concatenating frozen read-tier speech, so the content is real Marathi.

| Clip | Wall time | Real-time factor | Peak RSS |
|---|---|---|---|
| 5 s | 7.75 s | 1.55 | 748 MB |
| 30 s | 7.55 s | 0.25 | 810 MB |
| 120 s | 25.7 s | 0.21 | 810 MB |

Short clips are slower than real time: Whisper pads every input to a 30 second window, so a
5 second clip costs almost the same as a 30 second one. That is a serving fact worth having
in the README, because it changes the design (batch short utterances, or trim padding).

## Confidence-escalation curve: built, and uninformative on this baseline

The mechanism is implemented: accept locally above a confidence threshold, escalate the rest
to a cloud API, and report the share accepted against the WER on accepted audio. On the
Whisper-small baseline it produces a flat line, and that is the honest result:

| Accepted | Threshold (avg logprob) | WER on accepted | Escalated audio |
|---|---|---|---|
| 40% | -0.42 | 1.082 | 62.0% |
| 60% | -0.49 | 1.067 | 39.2% |
| 80% | -0.55 | 1.061 | 18.6% |
| 90% | -0.61 | 1.055 | 9.4% |

WER barely moves as the threshold tightens, because a model that is wrong nearly everywhere
has no confident subset that is right. The curve becomes meaningful only once the fine-tune
scores in the 0.1 to 0.4 range; the code and the report format are ready for that run, and
the curve will be regenerated then rather than quoted now.

## The two public Indic baselines: measured access blockers

The plan calls for a comparison against IndicWhisper and IndicConformer, and neither can be
run on this machine. Both reasons are measured, not assumed:

| Model | Status | Evidence |
|---|---|---|
| `ai4bharat/indicwhisper-small` | gated | the Hugging Face API returns 401 Unauthorized without a token |
| `ai4bharat/indic-conformer-600m-multilingual` | not runnable here | published as a 600M-parameter ONNX graph with external weight files (24 encoder layers plus per-language joint post-nets), which needs more RAM than this box has |
| `ai4bharat/indicconformer_stt_mr_hybrid_ctc_rnnt_large` | not runnable here | published as a single `.nemo` checkpoint, which needs the NeMo toolkit and its runtime |
| Whisper-medium (int8) as a scale check | out of memory | killed at 1.87 GB resident memory on a 2 GB box; Whisper-small int8 needs 810 MB |

So the baseline table is complete for Whisper-small on all three tiers, and the comparison
that the project's claim actually rests on is blocked on one of two things: a Hugging Face
token plus a GPU (Kaggle or rented), or a machine with more RAM. This is recorded here rather
than worked around with a proxy model, because a comparison against a proxy is not the
comparison the README promises.
