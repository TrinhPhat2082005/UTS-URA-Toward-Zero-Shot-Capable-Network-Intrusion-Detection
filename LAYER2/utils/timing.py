"""Wall-clock time of each stage of one sample, in seconds (time.perf_counter).

    t = StageTimer()
    with t("layer1"):
        ...
    t.as_dict()      # {"layer1": 0.0123}; a repeated stage name accumulates
"""
from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    def __init__(self):
        self.times = {}

    @contextmanager
    def __call__(self, stage):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.times[stage] = self.times.get(stage, 0.0) + (time.perf_counter() - t0)

    def as_dict(self):
        return dict(self.times)

    def total(self):
        return sum(self.times.values())
