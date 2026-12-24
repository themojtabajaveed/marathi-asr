# Frozen test set: Marathi ASR, tiered

Frozen 23 December 2026, before any training. Nothing in this directory may be
regenerated, filtered, or re-sampled after this commit. Changes require a new
version directory and a note saying why.

## Source

IndicVoices (AI4Bharat, CC BY 4.0, arXiv:2403.01926), read through the open
redistribution `PharynxAI/IndicVoices-marathi-10000` on Hugging Face (10,000
utterances, 1,197 speakers, about 19 hours, all Marathi). The redistribution does
not restate a licence on its card; the upstream licence is CC BY 4.0 and
attribution to AI4Bharat IndicVoices is carried in every manifest row.

## Tiers (200 utterances each, 600 total, 311 speakers, disjoint across tiers)

| Tier | Source scenario | Channel | Speakers | Audio |
|---|---|---|---|---|
| `read` | Read (prompted, studio) | clean 16 kHz | 139 | 31.8 min |
| `spontaneous` | Extempore (monologue) | clean 16 kHz | 74 | 32.2 min |
| `telephone` | Conversation (dialogue) | 8 kHz G.711 mu-law round trip, back to 16 kHz | 98 | 21.8 min |

`telephone` is **simulated telephony**, not real telephone recordings: the audio is
band-limited to 8 kHz, companded to 8-bit mu-law, and resampled back. Real
telephone audio from this corpus does not exist, so the tier measures the channel
effect, not the full effect of a real phone call (packet loss, handset, background).

## Rules applied

- utterances between 2.0 and 30.0 seconds with a non-empty transcript
- at most 3 utterances from any one speaker
- no speaker appears in more than one tier
- all 311 test speakers are excluded from any training set (`test_speakers.txt`)
- seed 20261223, sampling code in `freeze_testset.py` at the parent of this directory

## Verification

    python3 verify_freeze.py

It recomputes the SHA-256 of every wav against the manifest, checks the manifest
hash against `freeze.json`, and fails if any speaker appears in two tiers.

## Known limitations

- The 10,000-utterance pool is a sample of IndicVoices, not the full corpus. It is
  large enough to freeze a test set and too small to train on by itself.
- Conversation utterances contain two speakers; the transcript is the full
  turn text, so a single-speaker ASR system is measured with speaker overlap in
  that tier. This is deliberate: it is the hardest tier and it is reported as such.
- Transcripts are the corpus's own, unverified by a second reader. A hand-checked
  subsample is a later milestone, and its corrections must be recorded as a
  separate annotation file rather than edited into this manifest.
