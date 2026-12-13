"""Reference lookup, contrast table and report parser on small made-up inputs.

  python test_layer2.py      or      python -m pytest LAYER2/tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prompts                                  # noqa: E402
from evidence.contrast import contrast_table    # noqa: E402
from retrieval.store import ReferenceStore      # noqa: E402


def toy_store(tau_zd=None):
    """Three groups of SHAP vectors: A near the origin, B near (1, 0), C far away."""
    phi = np.array([[0, 0], [0.1, 0], [0, 0.1], [1, 0], [1.05, 0], [0.95, 0],
                    [5, 5], [5, 5.1], [5.1, 5], [5.2, 5], [5, 5.2], [5.1, 5.1]], dtype=float)
    return ReferenceStore(phi, list("AAABBBCCCCCC"), x=np.arange(24, dtype=float).reshape(12, 2),
                          feature_names=["f0", "f1"], base_feature_names=["f0", "f1"], tau_zd=tau_zd)


def test_label_is_the_majority_of_the_five_nearest():
    look = toy_store().lookup([0.02, 0.0])
    assert look.label == "A" and look.votes["A"] == 3 and set(look.winners.tolist()) == {0, 1, 2}
    assert len(look.neighbours) == 10 and np.all(np.diff(look.distances) >= 0)


def test_tie_goes_to_the_label_of_the_nearest_flow():
    phi = np.array([[0, 0], [0.2, 0], [1, 0], [0.9, 0], [3, 0]] + [[9, 9]] * 5, dtype=float)
    look = ReferenceStore(phi, list("AABBCDDDDD")).lookup([0.8, 0.0])
    assert look.votes["A"] == look.votes["B"] == 2 and look.label == "B"


def test_novelty_is_the_mean_distance_to_the_ten_nearest():
    s = toy_store(tau_zd=0.5)
    look = s.lookup([5.05, 5.05])
    assert look.novelty == np.mean(look.distances) and look.flagged == (look.novelty > 0.5)
    assert toy_store(tau_zd=1e9).lookup([50, 50]).flagged is False and s.lookup([50, 50]).flagged is True


def test_batch_lookup_equals_single_lookup():
    s, Q = toy_store(tau_zd=0.5), np.random.default_rng(0).normal(2, 2, (20, 2))
    for q, b in zip(Q, s.lookup_batch(Q, chunk=7)):
        a = s.lookup(q)
        assert a.label == b.label and a.flagged == b.flagged and np.isclose(a.novelty, b.novelty)


def test_contrast_table_counts_discrete_values():
    s = toy_store()
    look = s.lookup([1.0, 0.02])
    t = contrast_table([1.0, 0.02], {"f0": 7.0, "f1": 1.0}, s, look.winners, look.label, discrete=["f1"])
    assert t["label"] == "B" and t["n_precedents"] == 3 and [r["id"] for r in t["rows"]] == ["C1", "C2"]
    assert "(1/3)" in next(r for r in t["rows"] if r["feature"] == "f1")["x_ref"]
    assert "| C1 |" in prompts.render_contrast_table(t)


def test_contrast_table_sums_the_latent_dimensions():
    phi = np.tile([1.0, 0.2, 0.3], (10, 1))
    s = ReferenceStore(phi, ["A"] * 10, x=np.ones((10, 1)), feature_names=["f0", "ae_latent_0", "ae_latent_1"],
                       base_feature_names=["f0"])
    rows = contrast_table([1.0, 2.0, 3.0], {"f0": 1.0}, s, np.arange(5), "A", discrete=[])["rows"]
    latent = [r for r in rows if r["feature_key"] == "ae_latent"]
    assert len(latent) == 1 and np.isclose(latent[0]["phi_alert"], 5.0) and np.isclose(latent[0]["phi_ref"], 0.5)


REPORT = """## 1. SUMMARY
Layer 1 flagged a flow that matches SSH-BruteForce, mapped to T1110.001 [K:M-x-SSH].

## 2. WHY THE ALERT
- Destination port 22 is the SSH service port [E6][K:H2-PORT-22].

## 3. ATTACK ANALYSIS
- Many short connections fit password guessing [E1][K:B-T1110.001].

## 4. RECOMMENDED RESPONSE
- [K:G-T1110.001-M1036] Account lockout limits repeated guesses [E1].
The flow record does not show whether any login succeeded.
"""


def test_report_parser():
    allowed = ["E1", "E6", "K:M-x-SSH", "K:H2-PORT-22", "K:B-T1110.001", "K:G-T1110.001-M1036"]
    out = prompts.parse_report(REPORT, allowed)
    assert out["n_sections"] == 4 and out["parse_error"] is None and out["unknown_citations"] == []
    assert out["mitigations_chosen"] == ["K:G-T1110.001-M1036"] and out["technique_ids"] == ["T1110.001"]
    assert (out["n_units"], out["n_cited_units"]) == (4, 3)             # sections 2-4; the last sentence cites nothing
    bad = prompts.parse_report(REPORT + "\n## 5. EXTRA\ntext [E9]\n", allowed)
    assert bad["extra_sections"] == [5] and "extra_sections_5" in bad["parse_error"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("  ok", t.__name__)
    print(f"{len(tests)} tests passed")
