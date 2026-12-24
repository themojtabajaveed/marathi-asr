"""Devanagari-preserving text normalisation, applied identically to references and hypotheses.

Rules: Unicode NFC; Devanagari digits mapped to ASCII; all punctuation and symbols
removed (including the danda); zero-width characters removed; whitespace collapsed;
Latin text lowercased. Vowel signs (matras) and the nukta are NEVER stripped: stripping
them lowers WER artificially and flatters a fine-tune.
"""
import re, unicodedata

DIGITS = {ord(c): str(i) for i, c in enumerate('०१२३४५६७८९')}
ZW = dict.fromkeys(map(ord, '\u200b\u200c\u200d\ufeff'), None)

def normalise(text: str) -> str:
    if text is None:
        return ''
    t = unicodedata.normalize('NFC', text).translate(ZW).translate(DIGITS)
    t = re.sub(r'[\u0964\u0965\u0970]', ' ', t)      # danda, double danda, abbreviation sign
    t = re.sub(r'[^\w\s\u0900-\u097F]', ' ', t)   # keep word chars, space, Devanagari block
    t = re.sub(r'_', ' ', t)
    t = t.lower()
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def words(text: str):
    return normalise(text).split()

def chars(text: str):
    return list(normalise(text).replace(' ', ''))
