import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_layout():
    for d in ["demo", "eval", "benchmark", "benchmark/ground_truth",
              "benchmark/leakage", "benchmark/predictions",
              "benchmark/protocols", "benchmark/splits", "weights"]:
        assert (ROOT / d).is_dir(), d


def test_checkpoint_present():
    assert (ROOT / "weights/best_val.pt").stat().st_size > 10_000_000


def test_numbers_registry():
    json.loads((ROOT / "eval/numbers_registry.json").read_text())


def test_no_secrets_names():
    bad = {".env", "kaggle.json", "id_rsa"}
    assert not [p for p in ROOT.rglob("*") if p.name in bad]


def _spearman(x, y):
    """Spearman rho with average ranks for ties (no scipy needed)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den


def test_spearman_known_values():
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert _spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    # ties: known rho = 0.9486832980505138 (scipy.stats.spearmanr)
    rho = _spearman([1, 2, 2, 3], [1, 2, 3, 4])
    assert abs(rho - 0.9486832980505138) < 1e-12
    # one adjacent swap in n=5: rho = 1 - 6*2/(5*24) = 0.9
    assert abs(_spearman([1, 2, 3, 4, 5], [2, 1, 3, 4, 5]) - 0.9) < 1e-12


def test_headline_numbers_registry():
    reg = json.loads((ROOT / "eval/numbers_registry.json").read_text())
    by_key = {n["key"]: n for n in reg["numbers"]}
    expect = {
        "test529_spearman_mean": 0.6542282161,
        "test529_spearman_320_mean": 0.7703700859,
        "test529_spearman_348_mean": 0.7486632215,
        "test529_spearman_379_mean": 0.6924683539,
        "test529_spearman_413_mean": 0.6059635818,
        "test529_spearman_450_mean": 0.4536758375,
    }
    for key, value in expect.items():
        entry = by_key[key]
        assert entry["n"] == 529, key
        assert abs(entry["value"] - value) < 1e-9, key
