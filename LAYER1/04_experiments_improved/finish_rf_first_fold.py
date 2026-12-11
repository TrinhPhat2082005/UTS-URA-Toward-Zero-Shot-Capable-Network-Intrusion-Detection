"""Take over the active RF controller, preserve its Web worker, stop after Web only."""
import json
import os
from pathlib import Path
import time

import psutil
from run_rf_range_tuning import ART, OUT, now, save, report


def main():
    status_path = OUT / "status.json"
    old = json.loads(status_path.read_text())
    if old.get("state") != "running" or old.get("fold") != "Web":
        raise RuntimeError("expected active first Web fold; refusing automatic takeover")
    parent = psutil.Process(old["pid"])
    child = psutil.Process(old["child_pid"])
    if "run_rf_range_tuning.py" not in " ".join(parent.cmdline()):
        raise RuntimeError("controller PID identity mismatch")
    if "--worker Web" not in " ".join(child.cmdline()) or child.ppid() != parent.pid:
        raise RuntimeError("Web worker identity mismatch")
    parent.suspend()  # Prevent any transition to SSH while ownership changes.
    try:
        save(OUT / "scope_change.json", dict(requested_scope="Web only, including selected full refit and comparison",
             requested_at_utc=now(), previous_controller_pid=parent.pid, preserved_worker_pid=child.pid,
             worker_create_time=child.create_time(), original_plan_preserved=True, next_folds_authorized=False))
        # Only terminate the scheduling controller; leave the fitting worker alive.
        parent.terminate()
        parent.wait(timeout=10)
    except BaseException:
        if parent.is_running():
            parent.resume()
        raise
    state = {**old, "pid": os.getpid(), "previous_controller_pid": old["pid"],
             "expected_folds": 1, "expected_tuning_fits": 72, "expected_full_refits": 1,
             "scope": "Web only per user request", "handoff_at_utc": now()}
    save(status_path, state)
    print(f"TAKEOVER_OK preserved Web worker {child.pid}; stop after Web", flush=True)
    try:
        while True:
            try:
                exit_code = child.wait(timeout=10)
                break
            except psutil.TimeoutExpired:
                progress_path = OUT / "Web/progress.json"
                if progress_path.exists():
                    state["progress"] = json.loads(progress_path.read_text())
                state.update(updated_at_utc=now(), available_ram_gb=round(psutil.virtual_memory().available/2**30, 2))
                save(status_path, state)
        if exit_code != 0:
            raise RuntimeError(f"preserved Web worker exited with {exit_code}; inspect Web.log")
        score = ART / "scores/rf_range_tuned/S1/seed_0/Web.npz"
        meta = ART / "models/rf_range_tuned/S1/seed_0/Web/meta.json"
        if not score.exists() or not meta.exists() or json.loads(meta.read_text()).get("checkpoint_prediction_check") != "passed":
            raise RuntimeError("Web worker ended without committed verified refit")
        report()
        state.update(state="complete_requested_scope", completed_folds=["Web"], child_pid=None,
                     completed_at_utc=now(), stop_reason="User requested first-fold results before further analysis",
                     progress=json.loads((OUT / "Web/progress.json").read_text()))
        save(status_path, state)
        print("WEB_COMPLETE_STOPPED: no subsequent fold launched", flush=True)
    except BaseException as exc:
        state.update(state="failed", error=str(exc), updated_at_utc=now())
        save(status_path, state)
        raise


if __name__ == "__main__":
    main()
