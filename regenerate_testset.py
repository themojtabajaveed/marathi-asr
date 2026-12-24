"""Rebuild the frozen test set byte for byte, and verify it.

The 600 wavs are 138 MB compressed and cannot be shipped as an attachment, so they are
regenerated instead: same dataset revision, same seed, same sampling code, then every file is
checked against the SHA-256 recorded in manifest.jsonl.

    python3 regenerate_testset.py --verify            # expects an existing data/test
    python3 regenerate_testset.py --out /kaggle/working/test --verify

Dataset: PharynxAI/IndicVoices-marathi-10000, revision d8298736399a168b6e2eea06087a22f5242aad5a
(config default, split train, 3 parquet shards). Upstream: AI4Bharat IndicVoices, CC BY 4.0.
"""
import argparse, hashlib, io, json, os, random, sys
import numpy as np, pyarrow.parquet as pq, soundfile as sf
from scipy.signal import resample_poly

SEED = 20261223
N_PER_TIER = 200
REPO = 'PharynxAI/IndicVoices-marathi-10000'
REV = 'd8298736399a168b6e2eea06087a22f5242aad5a'
SHARDS = ['data/train-00000-of-00003.parquet', 'data/train-00001-of-00003.parquet',
          'data/train-00002-of-00003.parquet']
META = ['scenario', 'speaker_id', 'duration', 'text', 'normalized', 'verbatim', 'gender', 'district', 'state']

def mulaw(x, mu=255):
    x = np.clip(x, -1, 1)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu)
    y2 = q / mu * 2 - 1
    return np.sign(y2) * ((1 + mu) ** np.abs(y2) - 1) / mu

def telephone(x, sr):
    y = resample_poly(x, 8000, sr)
    y = mulaw(y)
    return resample_poly(y, sr, 8000)

def local_shards(src):
    return [os.path.join(src, os.path.basename(s)) for s in SHARDS]

def download(dest):
    from huggingface_hub import hf_hub_download
    os.makedirs(dest, exist_ok=True)
    return [hf_hub_download(REPO, s, revision=REV, repo_type='dataset', local_dir=dest) for s in SHARDS]

def pick(rows, scenario, used, n, rng):
    pool = [r for r in rows if r['scenario'] == scenario and r['speaker'] not in used
            and 2.0 <= (r['dur'] or 0) <= 30.0 and (r['text'] or '').strip()]
    by = {}
    for r in pool:
        by.setdefault(r['speaker'], []).append(r)
    spk = sorted(by); rng.shuffle(spk)
    out = []
    for s in spk:
        u = sorted(by[s], key=lambda r: (r['shard'], r['row'])); rng.shuffle(u)
        out += u[:3]
        if len(out) >= n: break
    return out[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-dir', default='/tmp/marathi-src')
    ap.add_argument('--out', default='data/test')
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    shards = local_shards(a.shard_dir)
    if not all(os.path.exists(s) for s in shards):
        shards = download(a.shard_dir)
    rows = []
    for si, sh in enumerate(shards):
        t = pq.read_table(sh, columns=META)
        d = t.to_pydict()
        for i in range(t.num_rows):
            rows.append({'shard': si, 'row': i, 'scenario': d['scenario'][i], 'speaker': d['speaker_id'][i],
                         'dur': d['duration'][i], 'text': d['text'][i], 'norm': d['normalized'][i],
                         'verb': d['verbatim'][i], 'gender': d['gender'][i],
                         'district': d['district'][i], 'state': d['state'][i]})
    rng = random.Random(SEED); used = set(); tiers = {}
    for tier, scen in (('read', 'Read'), ('spontaneous', 'Extempore'), ('telephone', 'Conversation')):
        tiers[tier] = pick(rows, scen, used, N_PER_TIER, rng)
        used |= {r['speaker'] for r in tiers[tier]}
    want = {}
    for t in tiers.values():
        for r in t:
            want.setdefault(r['shard'], set()).add(r['row'])
    audio = {}
    for si, sh in enumerate(shards):
        if si not in want: continue
        pf = pq.ParquetFile(sh); base = 0
        for batch in pf.iter_batches(batch_size=16, columns=['audio_filepath']):
            for j in range(batch.num_rows):
                gi = base + j
                if gi in want[si]:
                    audio[(si, gi)] = batch.column('audio_filepath')[j].as_py()['bytes']
            base += batch.num_rows
    bad = 0; n = 0
    manifest = [json.loads(l) for l in open(os.path.join(a.out, 'manifest.jsonl'))] if a.verify else None
    expect = {m['utt_id']: m for m in manifest} if manifest else {}
    for tier, items in tiers.items():
        os.makedirs(os.path.join(a.out, tier), exist_ok=True)
        for k, r in enumerate(items):
            utt = '%s-%04d' % (tier, k)
            x, sr = sf.read(io.BytesIO(audio[(r['shard'], r['row'])]), dtype='float32')
            if x.ndim > 1: x = x.mean(axis=1)
            if tier == 'telephone': x = telephone(x, sr)
            p = os.path.join(a.out, tier, utt + '.wav')
            sf.write(p, x.astype('float32'), 16000, subtype='PCM_16')
            n += 1
            if a.verify:
                h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
                if expect.get(utt, {}).get('sha256_wav') != h:
                    bad += 1
                    print('MISMATCH', utt)
    print(json.dumps({'written': n, 'verified': bool(a.verify), 'mismatches': bad,
                      'speakers': len(used), 'per_tier': {k: len(v) for k, v in tiers.items()}}))
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
