"""Final full run: every experiment of the article in one resumable command.

    python run_all.py --quick                       # functional test of the whole pipeline (about 30-60 minutes)
    python run_all.py                               # the full run
    python run_all.py --v2-results results          # optional: also compare with the version 2 temporal results

What it does, in order (each stage resumes where it stopped if the run is interrupted):
    tests      unit tests (the run stops if any fails)
    cv         cross-validation design: D1-D7, sensitivity, inductive repair, diagnostics, figures
    cv21       recency/monetary controls, matched history loss, spend task (cross-validation)
    temporal   availability-correct temporal design at 2011-09-01, 90-day horizon, D1-D7, both tasks
    horizon60  fragmentation at the 60-day horizon
    budgets    AutoML with 120 and 300 seconds (clean and D1 0.4, 5 realizations)
    cutoffs    test cutoffs 2011-03-01 and 2011-06-01
    figures    Figure 6 (primary contrasts, both designs)
    verify     completeness checks of every stage -> verify_report.txt

Timing: timing.csv gets one row per stage and session with the wall-clock time, the time the computer was
suspended (detected by a heartbeat every 30 seconds) and the active time = wall - suspended.
Sleep: on Windows, the script asks the system not to sleep while it runs (the screen may still turn off).
Closing the lid can still put a laptop to sleep unless the lid action is set to "Do nothing".
Everything printed is also written to run_log.txt.
"""
import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time

STAGES = ["tests", "cv", "cv21", "temporal", "horizon60", "budgets", "cutoffs", "figures", "verify"]


# ---------------------------------------------------------------- sleep prevention and suspension detection
class KeepAwake:
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __enter__(self):
        self.ok = False
        if sys.platform == "win32":
            self.ok = bool(ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED))
        log(f"sleep prevention: {'on (Windows will not sleep while the run is active)' if self.ok else 'not available on this system'}")
        return self

    def __exit__(self, *a):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)


class Heartbeat(threading.Thread):
    """Detects suspensions: if two beats are more than 2 minutes apart, the gap counts as suspended time."""

    def __init__(self, every=30):
        super().__init__(daemon=True)
        self.every, self.suspended, self.events = every, 0.0, []
        self._halt = threading.Event()
        self.last = time.time()

    def run(self):
        while not self._halt.wait(self.every):
            now = time.time()
            gap = now - self.last
            if gap > 4 * self.every:
                self.suspended += gap - self.every
                self.events.append((dt.datetime.fromtimestamp(self.last).isoformat(timespec="seconds"), round(gap / 60, 1)))
                log(f"WARNING: the computer was suspended or blocked for about {gap / 60:.1f} min "
                    f"(subtracted from the active time)")
            self.last = now

    def stop(self):
        self._halt.set()


# ---------------------------------------------------------------- logging
LOG = None


def log(msg):
    line = f"[{dt.datetime.now().isoformat(sep=' ', timespec='seconds')}] {msg}"
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


def run_cmd(cmd):
    """Run a command, echoing its output to the console and the log; returns the exit code."""
    log("$ " + " ".join(cmd))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env=env)
    for line in p.stdout:
        sys.stdout.write(line)
        if LOG:
            LOG.write(line)
            LOG.flush()
    return p.wait()


# ---------------------------------------------------------------- environment record
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def memory_gb():
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2 ** 30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except Exception:
        return None


def environment(args):
    from run_experiment import versions
    files = {}
    for f in sorted(os.listdir(args.data_dir)) if os.path.isdir(args.data_dir) else []:
        p = os.path.join(args.data_dir, f)
        if os.path.isfile(p):
            files[f] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    return {"started": dt.datetime.now().isoformat(timespec="seconds"), "quick": args.quick,
            "versions": versions(), "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "memory_gb": memory_gb(), "python_executable": sys.executable,
            "data_files": files, "argv": sys.argv}


# ---------------------------------------------------------------- stages
def stage_commands(stage, args, out):
    py = sys.executable
    common = ["--data-dir", args.data_dir] + (["--quick"] if args.quick else [])
    v21 = [py, "run_v21.py", "--results-dir", out] + common
    if stage == "tests":
        return [[py, "-m", "pytest", "-q", "tests"]]
    if stage == "cv":
        return [[py, "run_experiment.py", "--design", "cv", "--results-dir", os.path.join(out, "cv")] + common]
    if stage == "temporal":
        return [v21 + ["--part", "temporal"] + (["--v2-results", args.v2_results] if args.v2_results else [])]
    if stage in ("cv21", "horizon60", "budgets", "cutoffs"):
        return [v21 + ["--part", stage]]
    return None


def figures(out):
    import pandas as pd
    from sme_dq_ml.figures import fig_forest
    cv = pd.read_csv(os.path.join(out, "cv", "cv_primary_contrasts.csv"))
    t = pd.read_csv(os.path.join(out, "temporal", "temporal_contrasts.csv"))
    t = t[(t.task == "inactivity") & (t.cohort == "all") & (t.family == "primary")].copy()
    lab = {("drop", "D1 0.4 raw"): "D1 0.4 drop", ("repair gain", "D1 0.4 raw"): "D1 0.4 gain",
           ("drop", "D6 0.2 raw"): "D6 0.2 drop"}
    t["contrast"] = [lab.get((a, b), f"{b} {a}") for a, b in zip(t.contrast, t.B)]
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig_forest(cv, t, os.path.join(out, "figures"))
    log("Figure 6 written to figures/fig8_primary_contrasts.png")


def verify(out, quick):
    """Completeness checks; returns a list of (check, ok, detail)."""
    import pandas as pd
    from sme_dq_ml import v21
    from sme_dq_ml.config import Config
    cfg = Config.quick() if quick else Config()
    c21 = v21.Config21.quick() if quick else v21.Config21()
    checks = []

    def add(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    cvf = os.path.join(out, "cv", "results_raw.csv")
    add("cv: raw results present", os.path.exists(cvf))
    add("cv: primary contrasts present", os.path.exists(os.path.join(out, "cv", "cv_primary_contrasts.csv")))
    f = os.path.join(out, "cv21", "cv21_raw.csv")
    if os.path.exists(f):
        r = pd.read_csv(f)
        n = len(cfg.seeds) * cfg.n_folds * len(v21.cv21_conditions(cfg, c21)) * 8   # 4 inactivity + 4 spend models
        dup = r.duplicated(["seed", "fold", "defect", "level", "pipeline", "variant", "task", "model"]).sum()
        add("cv21: all evaluations present, no duplicates", len(r) == n and dup == 0, f"{len(r):,} of {n:,} rows, {dup} duplicates")
    else:
        add("cv21: raw results present", False)
    parts = [("temporal", v21.temporal21_conditions(cfg, c21), cfg.n_realizations),
             ("horizon_60", v21.horizon_conditions(c21), cfg.n_realizations)]
    parts += [(f"budget_{b}", v21.horizon_conditions(c21), cfg.n_realizations_long) for b in cfg.automl_long_seconds]
    parts += [(f"cutoff_{T}", v21.temporal21_conditions(cfg, c21, core=True), c21.n_realizations_cutoffs)
              for T in c21.extra_test_cutoffs]
    keys = ["realization", "defect", "level", "pipeline", "task", "model", "budget_s", "cohort"]
    for name, conds, R in parts:
        d = os.path.join(out, name)
        f = os.path.join(d, "temporal21_raw.csv")
        if not os.path.exists(f):
            add(f"{name}: raw results present", False)
            continue
        r = pd.read_csv(f)
        r["level"] = r["level"].round(2)
        have = set(zip(r.realization, r.defect, r.level, r.pipeline))
        miss = [(i, *c) for i in range(R) for c in conds if (i, c[0], round(c[1], 2), c[2]) not in have]
        npz = [(i, *c) for i in range(R) for c in conds
               if not os.path.exists(os.path.join(d, "predictions", f"r{i}_{c[0]}_{c[1]}_{c[2]}.npz"))]
        dup = r.duplicated(keys).sum()
        add(f"{name}: all conditions x realizations present", not miss and not npz,
            f"{len(conds)} conditions x {R} realizations; missing rows {len(miss)}, missing predictions {len(npz)}")
        add(f"{name}: no duplicate rows", dup == 0, f"{dup} duplicates")
        add(f"{name}: contrast table written", os.path.exists(os.path.join(d, f"{name}_contrasts.csv")))
    add("figures: Figure 6 written", os.path.exists(os.path.join(out, "figures", "fig8_primary_contrasts.png")))
    return checks


# ---------------------------------------------------------------- main
def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small configuration for a functional test")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=None, help="results folder (default results_final, or results_final_quick)")
    ap.add_argument("--v2-results", default=None, help="version 2 results folder, for the leakage comparison")
    ap.add_argument("--only", nargs="*", choices=STAGES, help="run only these stages")
    args = ap.parse_args()
    out = args.out or ("results_final_quick" if args.quick else "results_final")
    os.makedirs(out, exist_ok=True)
    LOG = open(os.path.join(out, "run_log.txt"), "a", encoding="utf-8")
    done_file, timing_file = os.path.join(out, "stages_done.json"), os.path.join(out, "timing.csv")
    done = json.load(open(done_file)) if os.path.exists(done_file) else []
    env_file = os.path.join(out, "environment.json")
    env = environment(args)
    if os.path.exists(env_file):
        old = json.load(open(env_file))
        if old["versions"] != env["versions"] or old["data_files"] != env["data_files"]:
            log("WARNING: library versions or data files differ from the start of this run; "
                "for one consistent run, delete the results folder and start again")
        env["started"] = old["started"]
    json.dump(env, open(env_file, "w"), indent=2)
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        open(os.path.join(out, "pip_freeze.txt"), "w").write(freeze)
    except Exception:
        pass
    log(f"=== run started; results in {out}/; versions {env['versions']}")
    if not os.path.exists(timing_file):
        open(timing_file, "w").write("stage,session_start,session_end,wall_min,suspended_min,active_min,status\n")

    stages = args.only or STAGES
    with KeepAwake():
        hb = Heartbeat()
        hb.start()
        try:
            for st in stages:
                if st in done and st != "verify":
                    log(f"--- {st}: already completed, skipped")
                    continue
                log(f"--- {st}: started")
                t0, s0 = time.time(), hb.suspended
                start = dt.datetime.now().isoformat(sep=" ", timespec="seconds")
                status = "completed"
                try:
                    cmds = stage_commands(st, args, out)
                    if cmds:
                        for c in cmds:
                            rc = run_cmd(c)
                            if rc != 0:
                                status = f"failed (exit code {rc})"
                                break
                    elif st == "figures":
                        figures(out)
                    elif st == "verify":
                        checks = verify(out, args.quick)
                        with open(os.path.join(out, "verify_report.txt"), "w", encoding="utf-8") as f:
                            for name, ok, detail in checks:
                                line = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"
                                f.write(line + "\n")
                                log(line)
                        if not all(ok for _, ok, _ in checks):
                            status = "failed (see verify_report.txt)"
                except KeyboardInterrupt:
                    status = "interrupted"
                    raise
                except Exception as e:
                    status = f"failed ({type(e).__name__}: {e})"
                finally:
                    wall = (time.time() - t0) / 60
                    sus = (hb.suspended - s0) / 60
                    end = dt.datetime.now().isoformat(sep=" ", timespec="seconds")
                    with open(timing_file, "a") as f:
                        f.write(f"{st},{start},{end},{wall:.1f},{sus:.1f},{wall - sus:.1f},{status}\n")
                    log(f"--- {st}: {status}; {wall - sus:.1f} min active ({wall:.1f} min wall, {sus:.1f} min suspended)")
                if status != "completed":
                    log("Run stopped. Fix the problem and run the same command again; completed stages are skipped.")
                    summarize(timing_file, out)
                    return 1
                if st != "verify":
                    done.append(st)
                    json.dump(done, open(done_file, "w"))
        finally:
            hb.stop()
    summarize(timing_file, out)
    return 0


def summarize(timing_file, out):
    import pandas as pd
    t = pd.read_csv(timing_file)
    s = t.groupby("stage", sort=False).agg(sessions=("status", "size"), active_min=("active_min", "sum"),
                                           wall_min=("wall_min", "sum"), suspended_min=("suspended_min", "sum"),
                                           last_status=("status", "last")).reset_index()
    s.loc[len(s)] = ["TOTAL", s.sessions.sum(), s.active_min.sum(), s.wall_min.sum(), s.suspended_min.sum(), ""]
    s["active_h"] = (s.active_min / 60).round(2)
    s.to_csv(os.path.join(out, "timing_summary.csv"), index=False)
    log("=== timing summary (active time excludes detected suspensions)\n" + s.round(1).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
