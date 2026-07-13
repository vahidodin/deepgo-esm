import numpy as np

AALETTER = [
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']
AANUM = len(AALETTER)
AAINDEX = dict()
for i in range(len(AALETTER)):
    AAINDEX[AALETTER[i]] = i + 1
INVALID_ACIDS = set(['U', 'O', 'B', 'Z', 'J', 'X', '*'])
MAXLEN = 2000
NGRAMS = {}
for i in range(20):
    for j in range(20):
        for k in range(20):
            ngram = AALETTER[i] + AALETTER[j] + AALETTER[k]
            index = 400 * i + 20 * j + k + 1
            NGRAMS[ngram] = index


def is_ok(seq):
    for c in seq:
        if c in INVALID_ACIDS:
            return False
    return True


def to_ngrams(seq):
    l = min(MAXLEN, len(seq) - 3)
    ngrams = np.zeros((l,), dtype=np.int32)
    for i in range(l):
        ngrams[i] = NGRAMS.get(seq[i: i + 3], 0)
    return ngrams


amino_acids_properties = {
    'A': {'hydrophobicity': 1.8, 'polarity': 0.0, 'molecular_size': 89.09, 'pI': 6.0},
    'R': {'hydrophobicity': -4.5, 'polarity': 52.0, 'molecular_size': 174.20, 'pI': 10.76},
    'N': {'hydrophobicity': -3.5, 'polarity': 3.38, 'molecular_size': 132.12, 'pI': 5.41},
    'D': {'hydrophobicity': -3.5, 'polarity': 49.7, 'molecular_size': 133.10, 'pI': 2.77},
    'C': {'hydrophobicity': 2.5, 'polarity': 1.48, 'molecular_size': 121.16, 'pI': 5.07},
    'Q': {'hydrophobicity': -3.5, 'polarity': 3.53, 'molecular_size': 146.15, 'pI': 5.65},
    'E': {'hydrophobicity': -3.5, 'polarity': 49.9, 'molecular_size': 147.13, 'pI': 3.22},
    'G': {'hydrophobicity': -0.4, 'polarity': 0.0, 'molecular_size': 75.07, 'pI': 5.97},
    'H': {'hydrophobicity': -3.2, 'polarity': 51.6, 'molecular_size': 155.16, 'pI': 7.59},
    'I': {'hydrophobicity': 4.5, 'polarity': 0.0, 'molecular_size': 131.17, 'pI': 6.02},
    'L': {'hydrophobicity': 3.8, 'polarity': 0.0, 'molecular_size': 131.17, 'pI': 5.98},
    'K': {'hydrophobicity': -3.9, 'polarity': 49.5, 'molecular_size': 146.19, 'pI': 9.74},
    'M': {'hydrophobicity': 1.9, 'polarity': 1.43, 'molecular_size': 149.21, 'pI': 5.74},
    'F': {'hydrophobicity': 2.8, 'polarity': 0.35, 'molecular_size': 165.19, 'pI': 5.48},
    'P': {'hydrophobicity': -1.6, 'polarity': 1.58, 'molecular_size': 115.13, 'pI': 6.30},
    'S': {'hydrophobicity': -0.8, 'polarity': 1.67, 'molecular_size': 105.09, 'pI': 5.68},
    'T': {'hydrophobicity': -0.7, 'polarity': 1.66, 'molecular_size': 119.12, 'pI': 5.60},
    'W': {'hydrophobicity': -0.9, 'polarity': 2.1, 'molecular_size': 204.23, 'pI': 5.89},
    'Y': {'hydrophobicity': -1.3, 'polarity': 1.61, 'molecular_size': 181.19, 'pI': 5.66},
    'V': {'hydrophobicity': 4.2, 'polarity': 0.13, 'molecular_size': 117.15, 'pI': 5.96},
}


def normalize_properties():
    properties = ['hydrophobicity', 'polarity', 'molecular_size', 'pI']
    for prop in properties:
        min_val = min(aa[prop] for aa in amino_acids_properties.values())
        max_val = max(aa[prop] for aa in amino_acids_properties.values())
        for aa in amino_acids_properties:
            amino_acids_properties[aa][prop] = (
                amino_acids_properties[aa][prop] - min_val) / (max_val - min_val)


normalize_properties()
normalized_amino_acids = amino_acids_properties


def to_onehot(seq, start=0):
    onehot = np.zeros((MAXLEN, 21 + 4), dtype=np.int32)
    l = min(MAXLEN, len(seq))
    for i in range(start, start + l):
        aa = seq[i - start]
        onehot[i, AAINDEX.get(seq[i - start], 0)] = 1
        if aa in normalized_amino_acids:
            onehot[i, 21] = normalized_amino_acids[aa]['hydrophobicity']
            onehot[i, 22] = normalized_amino_acids[aa]['polarity']
            onehot[i, 23] = normalized_amino_acids[aa]['molecular_size']
            onehot[i, 24] = normalized_amino_acids[aa]['pI']
    onehot[0:start, 0] = 1
    onehot[start + l:, 0] = 1
    return onehot
