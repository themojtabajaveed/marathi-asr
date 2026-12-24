"""Freeze a speaker-disjoint, tiered Marathi test set from the open IndicVoices Marathi sample.

Source: PharynxAI/IndicVoices-marathi-10000 (a redistribution of AI4Bharat IndicVoices,
CC BY 4.0 upstream). Tiers: read (Read scenario), spontaneous (Extempore), telephone
(Conversation utterances passed through an 8 kHz G.711 mu-law round trip).

Rules baked in:
- utterances 2.0-30.0 s, transcript present
- max 3 utterances per speaker
- speakers disjoint across tiers
- fixed seed; every file hashed; manifest order fixed
"""
import io, json, hashlib, random, os, sys
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

SEED = 20261223
N_PER_TIER = 200
SHARDS = ['src/ivmr-train-00000.parquet', 'src/ivmr-train-00001.parquet', 'src/ivmr-train-00002.parquet']
OUT = 'data/test'
META_COLS = ['scenario', 'speaker_id', 'duration', 'text', 'normalized', 'verbatim', 'gender', 'district', 'state']

def mulaw_roundtrip(x, mu=255):
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu)
    y2 = q / mu * 2 - 1
    return np.sign(y2) * ((1 + mu) ** np.abs(y2) - 1) / mu

def telephone(x, sr):
    y = resample_poly(x, 8000, sr)            # band-limit to 8 kHz
    y = mulaw_roundtrip(y)                    # 8-bit companded quantisation
    return resample_poly(y, sr, 8000)         # back to 16 kHz

def load_meta():
    rows = []
    for si, sh in enumerate(SHARDS):
        t = pq.read_table(sh, columns=META_COLS)
        d = t.to_pydict()
        for i in range(t.num_rows):
            rows.append({'shard': si, 'row': i, 'scenario': d['scenario'][i],
                         'speaker': d['speaker_id'][i], 'dur': d['duration'][i],
                         'text': d['text'][i], 'norm': d['normalized'][i], 'verb': d['verbatim'][i],
                         'gender': d['gender'][i], 'district': d['district'][i], 'state': d['state'][i]})
    return rows

def pick(rows, scenario, used_speakers, n, rng):
    pool = [r for r in rows if r['scenario'] == scenario and r['speaker'] not in used_speakers
            and 2.0 <= (r['dur'] or 0) <= 30.0 and (r['text'] or '').strip()]
    by_spk = {}
    for r in pool:
        by_spk.setdefault(r['speaker'], []).append(r)
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    chosen = []
    for spk in speakers:
        utts = sorted(by_spk[spk], key=lambda r: (r['shard'], r['row']))
        rng.shuffle(utts)
        for u in utts[:3]:
            chosen.append(u)
        if len(chosen) >= n:
            break
    return chosen[:n]

def main():
    rows = load_meta()
    print('pool rows', len(rows), 'speakers', len({r['speaker'] for r in rows}))
    rng = random.Random(SEED)
    used = set()
    tiers = {}
    tiers['read'] = pick(rows, 'Read', used, N_PER_TIER, rng)
    used |= {r['speaker'] for r in tiers['read']}
    tiers['spontaneous'] = pick(rows, 'Extempore', used, N_PER_TIER, rng)
    used |= {r['speaker'] for r in tiers['spontaneous']}
    tiers['telephone'] = pick(rows, 'Conversation', used, N_PER_TIER, rng)
    used |= {r['speaker'] for r in tiers['telephone']}

    os.makedirs(OUT, exist_ok=True)
    want = {}
    for tier, items in tiers.items():
        for r in items:
            want.setdefault(r['shard'], set()).add(r['row'])
    AUDIO = {}
    for si, sh in enumerate(SHARDS):
        if si not in want: continue
        pf = pq.ParquetFile(sh)
        base = 0
        for batch in pf.iter_batches(batch_size=16, columns=['audio_filepath']):
            n = batch.num_rows
            for j in range(n):
                gi = base + j
                if gi in want[si]:
                    AUDIO[(si, gi)] = batch.column('audio_filepath')[j].as_py()['bytes']
            base += n
        print('audio loaded shard', si, len(AUDIO), flush=True)
    manifest = []
    for tier, items in tiers.items():
        d = os.path.join(OUT, tier); os.makedirs(d, exist_ok=True)
        for k, r in enumerate(items):
            raw = AUDIO[(r['shard'], r['row'])]
            x, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=False)
            if x.ndim > 1: x = x.mean(axis=1)
            if tier == 'telephone':
                x = telephone(x, sr)
            utt = '%s-%04d' % (tier, k)
            p = os.path.join(d, utt + '.wav')
            sf.write(p, x.astype('float32'), 16000, subtype='PCM_16')
            pcm = np.round(np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()
            manifest.append({
                'utt_id': utt, 'tier': tier, 'file': os.path.relpath(p, 'data/test'),
                'source': 'IndicVoices (AI4Bharat) via PharynxAI/IndicVoices-marathi-10000',
                'source_shard': SHARDS[r['shard']], 'source_row': r['row'],
                'scenario': r['scenario'], 'speaker_id': r['speaker'],
                'duration_sec': round(len(x) / 16000.0, 3), 'source_duration_sec': round(r['dur'], 3),
                'channel': 'clean-16k' if tier != 'telephone' else 'telephone-sim-8k-mulaw',
                'transcript_raw': r['text'], 'transcript_normalized': r['norm'], 'transcript_verbatim': r['verb'],
                'gender': r['gender'], 'district': r['district'], 'state': r['state'],
                'sha256_wav': hashlib.sha256(open(p, 'rb').read()).hexdigest(),
                'sha256_pcm': hashlib.sha256(pcm).hexdigest(),
            })
    manifest.sort(key=lambda m: m['utt_id'])
    with open('data/test/manifest.jsonl', 'w') as f:
        for m in manifest: f.write(json.dumps(m, ensure_ascii=False) + '\n')
    with open('data/test/test_speakers.txt', 'w') as f:
        for spk in sorted(used): f.write(spk + '\n')
    with open('data/test/freeze.json', 'w') as f:
        json.dump({'seed': SEED, 'n_per_tier': N_PER_TIER, 'n_utterances': len(manifest),
                   'tiers': {t: len(v) for t, v in tiers.items()},
                   'speakers': len(used),
                   'manifest_sha256': hashlib.sha256(open('data/test/manifest.jsonl', 'rb').read()).hexdigest(),
                   'created_utc': '2026-12-23'}, f, indent=1)
    for t, v in tiers.items():
        dur = sum(m['duration_sec'] for m in manifest if m['tier'] == t)
        print(t, 'utts', len(v), 'speakers', len({r['speaker'] for r in v}), 'minutes', round(dur / 60, 1))
    print('total utts', len(manifest), 'speakers', len(used))

if __name__ == '__main__':
    main()
