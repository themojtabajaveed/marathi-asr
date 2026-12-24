"""Serving benchmark: int8 CPU real-time factor and memory at several clip lengths.

Clips are built by concatenating frozen read-tier wavs, so the content is real Marathi speech.
Measured on a single-core container with 2 GB RAM: a conservative lower bound for a laptop.
"""
import glob, json, os, resource, time
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel

def build(lengths, out='/tmp/clips'):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob('data/test/read/*.wav'))
    audio = []
    for f in files:
        x, sr = sf.read(f, dtype='float32')
        audio.append(x)
        if sum(len(a) for a in audio) / sr > max(lengths):
            break
    cat = np.concatenate(audio)
    paths = {}
    for L in lengths:
        n = int(L * sr)
        seg = cat[:n] if len(cat) >= n else np.pad(cat, (0, n - len(cat)))
        p = os.path.join(out, 'clip_%ds.wav' % L)
        sf.write(p, seg, sr, subtype='PCM_16')
        paths[L] = p
    return paths

def main():
    model = WhisperModel('small', device='cpu', compute_type='int8', cpu_threads=1)
    paths = build([5, 30, 120])
    rows = []
    for L, p in paths.items():
        t0 = time.time()
        segs, info = model.transcribe(p, language='mr', beam_size=1, vad_filter=False,
                                      condition_on_previous_text=False, without_timestamps=True,
                                      temperature=0.0)
        text = ' '.join(s.text for s in segs)
        el = time.time() - t0
        rows.append({'clip_sec': L, 'wall_sec': round(el, 2), 'rtf': round(el / L, 3),
                     'chars': len(text), 'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)})
    print(json.dumps(rows, indent=1))
    json.dump(rows, open('serve/bench_results.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
