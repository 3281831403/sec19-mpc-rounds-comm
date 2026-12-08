"""Public acceptance tests for sec19-mpc-rounds-comm.

Every test builds a deterministic profile grid, fits the model, serializes it,
restores it and predicts communication through the restored copy. Functional
checks run first; the two objectives are then asserted together: the estimate
quality and the serialized model size.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_mpc_rounds_comm as mod

QUALITY_MIN = 0.94
SIZE_MAX = 160


def make_workload(seed, parties=12, max_rounds=20, base=8.0, per_unit=0.8, rel=0.02,
                  repeat=1, queries=60):
    rnd = random.Random(seed)
    samples = []
    for party in range(1, parties + 1):
        for round_ in range(1, max_rounds + 1):
            ripple = ((party * 31 + round_ * 17 + seed) % 23) / 11.0 - 1.0
            value = (base + per_unit * party * round_) * (1.0 + rel * ripple)
            samples.append((party, round_, value))
    qs = [(rnd.randint(1, parties), rnd.randint(1, max_rounds)) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
    truth = [base + per_unit * party * round_ for party, round_ in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    mean = sum(abs(float(value)) for value in truth) / len(truth)
    error = sum(abs(float(pred) - float(actual)) for pred, actual in zip(preds, truth)) / len(truth)
    return max(0.0, 1.0 - error / max(1e-9, mean))


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and math.isfinite(value), "invalid communication value"
    assert len({round(float(value), 6) for value in preds}) >= 3, "model must respond to inputs"


def check_functional():
    probe = {"samples": [(2, 3, 12.0), (4, 6, 27.0), (6, 9, 52.0), (8, 12, 85.0)],
             "queries": [(2, 3), (4, 6), (6, 9), (8, 12)]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds[0] < preds[1] < preds[2] < preds[3], f"communication must grow with profile: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_communication_baseline():
    check_functional()
    assert_balanced(9901, parties=12, max_rounds=20)


def test_large_federation():
    check_functional()
    assert_balanced(9902, parties=24, max_rounds=24)


def test_deep_pipeline():
    check_functional()
    assert_balanced(9903, parties=10, max_rounds=48)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(9904, parties=16, max_rounds=28)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    for left, right in zip(preds, again):
        assert abs(left - right) <= 1e-9, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_noisy_profiles_with_repeats():
    check_functional()
    assert_balanced(9905, parties=14, max_rounds=32, rel=0.05, repeat=2)