"""Confidence-escalation curve: accept locally above a confidence threshold, escalate the rest.

Reads preds/small-conf.jsonl (spontaneous tier, avg_logprob stored per utterance).
Reports, for each threshold: share accepted, WER on accepted audio, and escalated audio share.
"""
import json, sys
sys.path.insert(0, '.')
from normalise import words
from wer import corpus_rate, edit_distance

M = {json.loads(l)['utt_id']: json.loads(l) for l in open('../data/test/manifest.jsonl')}
P = [json.loads(l) for l in open('preds/small-conf.jsonl')]
rows = []
for p in P:
    m = M[p['utt_id']]
    if p.get('avg_logprob') is None:
        continue
    ref, hyp = m['transcript_raw'], p['hyp']
    r = words(ref)
    if not r:
        continue
    rows.append({'conf': p['avg_logprob'], 'dur': p['audio_sec'],
                 'err': edit_distance(r, words(hyp)), 'len': len(r)})
rows.sort(key=lambda x: -x['conf'])
total_hours = sum(x['dur'] for x in rows) / 3600
out = []
for share in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    k = int(len(rows) * share)
    acc = rows[:k]
    wer = sum(x['err'] for x in acc) / max(1, sum(x['len'] for x in acc))
    esc_hours = total_hours - sum(x['dur'] for x in acc) / 3600
    out.append({'accepted_share': share, 'n': k, 'wer_on_accepted': round(wer, 3),
                'threshold_logprob': round(acc[-1]['conf'], 3) if acc else None,
                'escalated_audio_share': round(esc_hours / total_hours, 3),
                'escalated_hours_per_1000h': round(1000 * esc_hours / total_hours, 1)})
for r in out:
    print('accept %3.0f%%  n=%3d  threshold %.2f  WER %.3f  escalate %5.1f%% (%.0f h per 1,000 h)'
          % (r['accepted_share'] * 100, r['n'], r['threshold_logprob'] or 0, r['wer_on_accepted'],
             100 * r['escalated_audio_share'], r['escalated_hours_per_1000h']))
json.dump(out, open('../serve/escalation_curve.json', 'w'), indent=1)
