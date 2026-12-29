"""Rescore any prediction file against the frozen test set, in one command.

    python3 eval/rescore.py --preds eval/preds/small.jsonl
    python3 eval/rescore.py --preds finetune/preds/finetuned.jsonl --markdown

Checks that the file covers every frozen utterance exactly once, then reports WER and CER per
tier with bootstrap intervals, using the same normaliser and the same scorer as the baseline.
Exits non-zero if coverage is incomplete, so a partial run cannot be quoted as a result.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalise import words, chars
from wer import corpus_rate, bootstrap_ci

TIERS = ('read', 'spontaneous', 'telephone')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--manifest', default='data/test/manifest.jsonl')
    ap.add_argument('--markdown', action='store_true')
    a = ap.parse_args()
    manifest = {json.loads(l)['utt_id']: json.loads(l) for l in open(a.manifest)}
    preds = {}
    for line in open(a.preds):
        rec = json.loads(line)
        preds[rec['utt_id']] = rec
    missing = sorted(set(manifest) - set(preds))
    extra = sorted(set(preds) - set(manifest))
    dupes = len(preds) != sum(1 for _ in open(a.preds))
    if missing or extra or dupes:
        print(json.dumps({'ok': False, 'missing': len(missing), 'extra': len(extra),
                          'duplicate_lines': dupes, 'missing_sample': missing[:5]}))
        sys.exit(1)
    rows = []
    for tier in TIERS:
        pairs = [(manifest[u]['transcript_raw'], preds[u]['hyp'])
                 for u in manifest if manifest[u]['tier'] == tier]
        if not pairs:
            continue
        w = corpus_rate(pairs, words); c = corpus_rate(pairs, chars)
        lo, hi = bootstrap_ci(pairs, words, n=400)
        rows.append({'tier': tier, 'n': len(pairs), 'wer': round(w, 4), 'ci_low': round(lo, 4),
                     'ci_high': round(hi, 4), 'cer': round(c, 4)})
    allp = [(manifest[u]['transcript_raw'], preds[u]['hyp']) for u in manifest]
    overall = {'tier': 'all', 'n': len(allp), 'wer': round(corpus_rate(allp, words), 4),
               'cer': round(corpus_rate(allp, chars), 4)}
    print(json.dumps({'ok': True, 'preds': a.preds, 'rows': rows, 'overall': overall}, indent=1))
    if a.markdown:
        print('\n| Tier | n | WER | 95% CI | CER |')
        print('|---|---|---|---|---|')
        for r in rows + [overall]:
            ci = ('%.3f - %.3f' % (r['ci_low'], r['ci_high'])) if 'ci_low' in r else '-'
            print('| %s | %d | %.3f | %s | %.3f |' % (r['tier'], r['n'], r['wer'], ci, r['cer']))

if __name__ == '__main__':
    main()
