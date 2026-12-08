"""Secure aggregation cost table.

Communication grows with the product of the party count and the round count
(every round, each party exchanges a share with every other participant),
plus a fixed per-run overhead. The model therefore keeps four coefficients:
a constant, a linear party term, a linear round term and the party-round
interaction that dominates large profiles. Keeping the interaction term is
what makes estimates stay accurate as the envelope grows.
"""

import math
import struct

_MAGIC = b"MC2"
_TERMS = 4
_PACK = ">dddd"


def _solve(matrix, vector, ridge=0.0):
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for index in range(size):
        aug[index][index] += ridge
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-15:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [left - factor * right for left, right in zip(aug[row], aug[col])]
    return [aug[row][size] for row in range(size)]


def _features(parties, rounds):
    parties = float(parties)
    rounds = float(rounds)
    return (1.0, parties, rounds, parties * rounds)


def _normal_equations(samples):
    matrix = [[0.0] * _TERMS for _ in range(_TERMS)]
    vector = [0.0] * _TERMS
    for parties, rounds, comm_kb in samples:
        features = _features(parties, rounds)
        y = float(comm_kb)
        for left in range(_TERMS):
            for right in range(_TERMS):
                matrix[left][right] += features[left] * features[right]
            vector[left] += features[left] * y
    return matrix, vector


def fit(samples):
    matrix, vector = _normal_equations(samples)
    coefficients = _solve(matrix, vector)
    if coefficients is None:
        # Under-determined or collinear probe: regularize towards a stable fit.
        trace = sum(matrix[index][index] for index in range(_TERMS)) / _TERMS
        offset = max(1.0, trace)
        for scale in (1e-12, 1e-9, 1e-6, 1e-3):
            coefficients = _solve(matrix, vector, ridge=scale * offset)
            if coefficients is not None:
                break
    if coefficients is None:
        coefficients = [0.0] * _TERMS
    coefficients = [float(value) if math.isfinite(value) else 0.0 for value in coefficients]
    return {"coefficients": coefficients}


def score(model, queries):
    coefficients = model["coefficients"]
    out = []
    for query in queries:
        features = _features(query[0], query[1])
        out.append(float(sum(coefficients[i] * features[i] for i in range(_TERMS))))
    return out


def serialize(model):
    coefficients = model["coefficients"]
    return _MAGIC + struct.pack(_PACK, *[float(value) for value in coefficients[:_TERMS]])


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported cost table format")
    payload = data[3:]
    if len(payload) != struct.calcsize(_PACK):
        raise ValueError("malformed cost table payload")
    values = struct.unpack(_PACK, payload)
    return {"coefficients": [float(value) for value in values]}
