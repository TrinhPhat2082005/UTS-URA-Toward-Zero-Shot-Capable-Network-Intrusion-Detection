"""Checks that chronological splitting and RAM-bounded scoring preserve the protocol."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import data
from common import C, FEATURE_SETS
from build_temporal_splits import DAYS, choose_rows
from refit_tuned import _test_scores


class TemporalChecks(unittest.TestCase):
    def test_time_boundaries_and_duplicates(self):
        rows = []
        for split, timestamp in [("train", "2018-02-22 18:00:00"),
                                 ("val", "2018-02-23 18:00:00"),
                                 ("test", "2018-03-01 18:00:00")]:
            for gid in range(20):
                rows.append({"day": DAYS[split][-1 if split == "train" else 0],
                             "Timestamp": timestamp, "group_id": gid})
        rows.append({"day": DAYS["val"][0], "Timestamp": "2018-02-21 18:00:00", "group_id": 100})
        frame = pd.DataFrame(rows)
        sizes = dict(train=5, val=5, test=5)
        indices, info = choose_rows(frame, 0, sizes)
        again, _ = choose_rows(frame, 0, sizes)
        groups = [set(frame.iloc[indices[k]].group_id) for k in indices]
        for k in indices:
            np.testing.assert_array_equal(indices[k], again[k])
            self.assertEqual(len(indices[k]), 5)
            self.assertNotIn(60, indices[k])
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            self.assertFalse(groups[a] & groups[b])
        self.assertEqual(info["val"]["timestamp_boundary_exclusions"], 1)

    def test_streaming_preserves_test_rows_and_scores(self):
        cols = FEATURE_SETS["S1"]
        benign = pd.DataFrame(np.arange(11 * len(cols), dtype=np.float32).reshape(11, -1), columns=cols)
        benign["label"] = C.BENIGN_LABEL
        attack = pd.DataFrame(np.arange(17 * len(cols), dtype=np.float32).reshape(17, -1), columns=cols)
        attack["fold_group"] = ["Web" if i % 3 else "Bot" for i in range(17)]
        attack["label"] = [C.FOLD_GROUPS[g][0] for g in attack.fold_group]
        expected = data._part([benign, attack[attack.fold_group == "Web"]], "S1")
        previous = data.SPLITS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "seed_0").mkdir()
            (root / "pools").mkdir()
            benign.to_parquet(root / "seed_0" / "benign_test.parquet", index=False)
            attack.to_parquet(root / "pools" / "attack_all.parquet", index=False)
            try:
                data.SPLITS = root
                parts = list(data.iter_test_a(0, "Web", "S1", batch_size=4))
                np.testing.assert_array_equal(np.concatenate([p.X for p in parts]), expected.X)
                np.testing.assert_array_equal(np.concatenate([p.label for p in parts]), expected.label)
                predictors = [lambda X: X[:, 0] / 100, lambda X: X[:, 1] / 100]
                streamed = _test_scores({}, 0, "Web", "S1", predictors)
                loaded = _test_scores({"test": expected}, 0, "Web", "S1", predictors)
                for actual, reference in zip(streamed[0], loaded[0]):
                    np.testing.assert_array_equal(actual, reference)
                np.testing.assert_array_equal(streamed[1], loaded[1])
                np.testing.assert_array_equal(streamed[2], loaded[2])
            finally:
                data.SPLITS = previous


if __name__ == "__main__":
    unittest.main()
