"""Resumable baseline runner: transcribe the frozen test set with a faster-whisper model."""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalise import words, chars
from wer import corpus_rate, bootstrap_ci

import re
REP = re.compile(r'(.{2,20}?)\1{2,}')

def repeated(text):
    """True when a substring of 2-20 chars repeats 3+ times in a row (Whisper loop)."""
    return bool(REP.search(text))

def collapse(text):
    """Collapse decoder loops: a 2-20 char unit repeated 3+ times, and single words repeated 3+ times.

    Applied identically to every model's output, and recorded in RESULTS.md as a post-process,
    so the comparison between models stays fair.
    """
    prev = None
    while prev != text:
        prev = text
        text = REP.sub(r'\1', text)
        text = re.sub(r'\b(\S+)( \1\b){2,}', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()

def decode(model, path):
    segs, info = model.transcribe(path, language='mr', beam_size=1, vad_filter=False,
                                  condition_on_previous_text=False, without_timestamps=True,
                                  temperature=0.0)
    segs = list(segs)                      # materialise: a generator cannot be read twice
    hyp = ' '.join(s.text for s in segs)
    lps = [s.avg_logprob for s in segs if s.avg_logprob is not None]
    return collapse(hyp), info, repeated(hyp), (sum(lps) / len(lps) if lps else None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='small')
    ap.add_argument('--per-tier', type=int, default=0, help='0 = all')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out-dir', default='preds')
    ap.add_argument('--budget', type=float, default=0, help='seconds of work before exiting cleanly')
    ap.add_argument('--tier', default='', help='only this tier')
    ap.add_argument('--tag', default='', help='suffix for the output file, e.g. conf')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, '%s%s.jsonl' % (a.model, ('-' + a.tag) if a.tag else ''))
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)['utt_id'])
            except Exception: pass
    manifest = [json.loads(l) for l in open('../data/test/manifest.jsonl')]
    if a.tier:
        manifest = [m for m in manifest if m['tier'] == a.tier]
    if a.per_tier:
        keep = []
        for tier in ('read', 'spontaneous', 'telephone'):
            keep += [m for m in manifest if m['tier'] == tier][:a.per_tier]
        manifest = keep
    todo = [m for m in manifest if m['utt_id'] not in done]
    tstart = time.time()
    if todo:
        from faster_whisper import WhisperModel
        t0 = time.time()
        model = WhisperModel(a.model, device='cpu', compute_type='int8', cpu_threads=a.threads)
        print('loaded in %.1fs' % (time.time() - t0), flush=True)
        f = open(out, 'a')
        for i, m in enumerate(todo, 1):
            if a.budget and time.time() - tstart > a.budget:
                print('budget reached after %d/%d' % (i - 1, len(todo)), flush=True)
                break
            t1 = time.time()
            hyp, info, retried, alp = decode(model, os.path.join('../data/test', m['file']))
            f.write(json.dumps({'utt_id': m['utt_id'], 'tier': m['tier'], 'model': a.model,
                                'hyp': hyp, 'audio_sec': round(info.duration, 2),
                                'retried': retried, 'avg_logprob': alp,
                                'elapsed_sec': round(time.time() - t1, 2)}) + '\n')
            f.flush()
            if i % 5 == 0:
                print('%d/%d  %.1fs audio in %.1fs' % (i, len(todo), info.duration, time.time() - t1), flush=True)
    # score
    preds = {}
    for l in open(out):
        d = json.loads(l); preds[d['utt_id']] = d
    rows = []
    for m in manifest:
        p = preds.get(m['utt_id'])
        if not p: continue
        rows.append((m['tier'], m['transcript_raw'], p['hyp']))
    print('\n%-14s %5s %8s %8s %8s' % ('tier', 'n', 'WER', 'CER', 'WER95CI'))
    for tier in ('read', 'spontaneous', 'telephone'):
        pairs = [(r, h) for t, r, h in rows if t == tier]
        if not pairs: continue
        w = corpus_rate(pairs, words); c = corpus_rate(pairs, chars)
        lo, hi = bootstrap_ci(pairs, words, n=300)
        print('%-14s %5d %8.3f %8.3f  [%.3f, %.3f]' % (tier, len(pairs), w, c, lo, hi))
    allp = [(r, h) for t, r, h in rows]
    if allp:
        print('%-14s %5d %8.3f %8.3f' % ('ALL', len(allp), corpus_rate(allp, words), corpus_rate(allp, chars)))

if __name__ == '__main__':
    main()
