"""WER/CER with a bootstrap confidence interval, no external deps."""
import random
from normalise import words, chars

def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def rate(ref, hyp, unit=words):
    r, h = unit(ref), unit(hyp)
    if not r:
        return None
    return edit_distance(r, h) / len(r)

def corpus_rate(pairs, unit=words):
    num = 0; den = 0
    for ref, hyp in pairs:
        r, h = unit(ref), unit(hyp)
        if not r: continue
        num += edit_distance(r, h); den += len(r)
    return num / den if den else None

def bootstrap_ci(pairs, unit=words, n=1000, seed=7):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        v = corpus_rate(s, unit)
        if v is not None: vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
