"""Build the error-review sheet Mojtaba fills in himself (D9).

Writes errors_top100.csv and review.html next to the test data. The HTML plays the clip from
its relative path, so it works when the repo is opened locally; nothing is uploaded anywhere.
"""
import csv, html, json, sys
sys.path.insert(0, '.')
from normalise import words
from wer import edit_distance

M = {json.loads(l)['utt_id']: json.loads(l) for l in open('../data/test/manifest.jsonl')}
P = [json.loads(l) for l in open('preds/small.jsonl')]
rows = []
for p in P:
    m = M[p['utt_id']]
    ref, hyp = m['transcript_raw'], p['hyp']
    r = words(ref)
    if not r:
        continue
    rows.append({'utt_id': p['utt_id'], 'tier': p['tier'], 'file': m['file'],
                 'duration_sec': m['duration_sec'], 'speaker_id': m['speaker_id'],
                 'reference': ref, 'hypothesis': hyp,
                 'wer': round(edit_distance(r, words(hyp)) / len(r), 3)})
rows.sort(key=lambda x: -x['wer'])
# 60 spontaneous or telephone (where the project's question lives) plus 40 read
pick = [r for r in rows if r['tier'] != 'read'][:60] + [r for r in rows if r['tier'] == 'read'][:40]
cols = ['utt_id', 'tier', 'file', 'duration_sec', 'speaker_id', 'wer', 'reference', 'hypothesis',
        'error_type', 'note']
with open('errors_top100.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in pick:
        r = dict(r); r['error_type'] = ''; r['note'] = ''
        w.writerow({k: r[k] for k in cols})
opts = ['named entity', 'numeral or date', 'dialect or pronunciation', 'clipping or truncation',
        'code-switch (Hindi/English)', 'hallucination or loop', 'reference itself wrong', 'other']
parts = ["""<!doctype html><meta charset="utf-8"><title>Marathi error review</title>
<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;line-height:1.5}
.card{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}
.ref{color:#0a5}.hyp{color:#a30}small{color:#666}</style>
<h1>Marathi error review, 100 utterances</h1>
<p>Listen, read the reference and the hypothesis, and pick the main error type. The point is
your judgement as a Marathi speaker: is this a dialect difference, a named entity, a numeral,
a clipping, a code-switch, or the model inventing words. Save your answers in
<code>errors_top100.csv</code> in the same rows.</p>"""]
for r in pick:
    o = ''.join('<option>%s</option>' % html.escape(x) for x in opts)
    parts.append('<div class="card"><small>%s | %s | %.1fs | speaker %s | WER %.2f</small>'
                 '<audio controls src="../data/test/%s"></audio>'
                 '<p class="ref">REF: %s</p><p class="hyp">HYP: %s</p>'
                 '<select><option value="">choose</option>%s</select> '
                 '<input placeholder="note" size="30"></div>'
                 % (r['utt_id'], r['tier'], r['duration_sec'], r['speaker_id'], r['wer'],
                    html.escape(r['file']), html.escape(r['reference']), html.escape(r['hypothesis']), o))
open('review.html', 'w').write('\n'.join(parts))
print('wrote errors_top100.csv and review.html with', len(pick), 'utterances')
