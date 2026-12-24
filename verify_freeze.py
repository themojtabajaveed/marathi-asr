"""Verify the frozen test set: hashes, counts, speaker disjointness."""
import json, hashlib, sys, os, collections
M = [json.loads(l) for l in open('data/test/manifest.jsonl')]
bad = []
for m in M:
    p = os.path.join('data/test', m['file'])
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if h != m['sha256_wav']:
        bad.append((m['utt_id'], 'hash'))
tiers = collections.defaultdict(set)
for m in M:
    tiers[m['tier']].add(m['speaker_id'])
names = list(tiers)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        ov = tiers[names[i]] & tiers[names[j]]
        if ov:
            bad.append((names[i] + '/' + names[j], 'speaker overlap %d' % len(ov)))
fz = json.load(open('data/test/freeze.json'))
mh = hashlib.sha256(open('data/test/manifest.jsonl', 'rb').read()).hexdigest()
print('utterances', len(M), 'tiers', {k: sum(1 for m in M if m['tier'] == k) for k in tiers})
print('speakers per tier', {k: len(v) for k, v in tiers.items()}, 'total', len(set().union(*tiers.values())))
print('manifest sha256', mh, 'recorded', fz['manifest_sha256'], 'match', mh == fz['manifest_sha256'])
print('problems', bad if bad else 'none')
sys.exit(1 if bad or mh != fz['manifest_sha256'] else 0)
