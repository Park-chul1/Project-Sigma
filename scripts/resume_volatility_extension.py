"""Resume the fixed 2025–2026 extension sequentially with a memory guard.

Only processes started by this runner are signalled. The guard is sampled and
cannot guarantee a hard kernel memory limit; it leaves headroom and records a
failed stage instead of pretending partial outputs are complete. Completed
stages are reused only when commands, code, inputs, outputs and manifests agree.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
START, END, EVALUATION_START = "2019-01-01", "2026-11-27", "2025-01-01"
SETTINGS = dict(lookback=20, min_train_sessions=252, test_sessions=21,
                alpha=.01, min_coverage=.5, expansion_threshold=1.5)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def fingerprints(paths):
    """Read stat identities, plus JSON contents; never load large data files."""
    result = {}
    for path in map(Path, paths):
        stat = path.stat()
        item = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if path.suffix == ".json":
            item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        result[str(path.resolve())] = item
    return result


def _pgpass_fields(line):
    result, field, escaped = [], "", False
    for char in line:
        if escaped:
            field += char
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == ":":
            result.append(field)
            field = ""
        else:
            field += char
    return result + [field]


def credential_environment(environment):
    """Resolve only the username; libpq continues to read the password itself."""
    env = dict(environment)
    if env.get("WRDS_USERNAME"):
        return env
    path = Path(env.get("PGPASSFILE", str(Path.home() / ".pgpass")))
    users = set()
    try:
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fields = _pgpass_fields(line)
            if len(fields) == 5 and all(a in ("*", b) for a, b in zip(
                    fields[:3], ("wrds-pgdata.wharton.upenn.edu", "9737", "wrds"))):
                if fields[3] != "*":
                    users.add(fields[3])
    except OSError:
        raise RuntimeError("Cannot read the existing WRDS credential file; set WRDS_USERNAME and libpq credentials.") from None
    if len(users) != 1:
        raise RuntimeError("Expected one unambiguous WRDS username in the existing credential file.")
    env["WRDS_USERNAME"] = users.pop()
    return env


def available_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("MemAvailable is unavailable; cannot enforce the memory guard")


def group_rss_kib(group):
    """Sum resident bytes of this job's dedicated process group only."""
    total = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            # After comm: state, ppid, pgrp, session, ...
            if int(stat[2]) != group:
                continue
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            # Processes can exit between /proc reads.
            continue
    return total


def stop_owned_process_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def supervise(command, log_path, timing_path, env, max_rss_kib, min_available_kib,
              poll_seconds=1.0):
    """Return a stage record; preserve stdout/stderr in its unique log file."""
    started = time.monotonic()
    measured = ["/usr/bin/time", "-v", "-o", str(timing_path), *command]
    peak, reason, process = 0, None, None
    with Path(log_path).open("x") as log:
        try:
            if available_kib() < min_available_kib:
                reason = "insufficient_system_available_memory_before_start"
                return dict(returncode=125, guard_reason=reason, peak_group_rss_kib=0,
                            elapsed_seconds=0, started_utc=utcnow())
            process = subprocess.Popen(measured, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                rss = group_rss_kib(process.pid)
                peak = max(peak, rss)
                if rss > max_rss_kib:
                    reason = "job_resident_memory_limit"
                elif available_kib() < min_available_kib:
                    reason = "system_available_memory_reserve"
                if reason:
                    print(f"Memory guard stopped this stage: {reason}", file=log, flush=True)
                    stop_owned_process_group(process)
                    break
                time.sleep(poll_seconds)
            return dict(returncode=125 if reason else process.returncode,
                        guard_reason=reason, peak_group_rss_kib=peak,
                        elapsed_seconds=round(time.monotonic() - started, 3))
        except BaseException:
            if process is not None:
                stop_owned_process_group(process)
            raise


@dataclass
class Stage:
    name: str
    arguments: list[str]
    inputs: list[Path]
    outputs: list[Path]
    code: list[Path]

    def signature(self):
        signature = dict(arguments=self.arguments, inputs=fingerprints(self.inputs), code={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.code})
        if self.name == "previous_rank_followthrough":
            provenance = read_json(self.arguments[self.arguments.index("--provenance") + 1])
            # stamp() rewrites status/timestamps in this file before and after
            # every stage. Only the diagnostic's fixed research inputs count.
            signature["registration"] = {
                "previous_rank_followthrough": provenance["previous_rank_followthrough"],
                "parameters": {name: provenance["parameters"][name]
                               for name in ("lookback", "expansion_threshold")},
            }
        return signature


def stages(input_dir, report, cache_dir, baseline, baseline_report=None):
    baseline_report = Path(baseline_report) if baseline_report else ROOT / "reports/volatility"
    source_names = ["pipeline_summary.json", "tickers.csv", "dates.csv", "daily_bars.parquet",
                    "nasdaq_membership.parquet", "financials_flat.parquet", "financials_ttm.parquet"]
    source = [input_dir / name for name in source_names]
    scripts = lambda *names: [ROOT / "scripts" / name for name in names]
    code = lambda *names: [ROOT / "factor_pipeline" / name for name in names]
    yield Stage("collection", ["scripts/run_clean_pipeline.py", "--data-only", "--stream-daily-bars",
        "--start", START, "--end", END, "--ambiguous-fundamentals", "drop", "--out-dir", str(input_dir),
        "--cache-dir", str(cache_dir)], [], source,
        scripts("run_clean_pipeline.py") + code("wrds_client.py", "fundamental_factors.py"))
    audit = report / "data_audit"
    yield Stage("source_audit", ["scripts/audit_volatility_sources.py", "--input-dir", str(input_dir),
        "--output-dir", str(audit), "--baseline-dir", str(baseline)], source + [baseline / x for x in source_names if (baseline / x).exists()],
        [audit / "source_quality.json", audit / "snapshot_comparison.json"],
        scripts("audit_volatility_sources.py", "compare_volatility_research.py"))
    run_outputs = []
    for horizon in (5, 20):
        out = report / f"h{horizon}"
        outputs = [out / name for name in ["experiment_manifest.json", "walk_forward_predictions.csv",
                   "metrics_by_date.csv", "metrics_summary.csv", "latest_research_ranking.csv",
                   "historical_neighbors.csv", "latest_coefficients.csv", "label_coverage.csv",
                   "label_coverage_by_year_termination.csv"]]
        run_outputs.extend(outputs)
        yield Stage(f"h{horizon}", ["scripts/run_volatility_research.py", "--input-dir", str(input_dir),
            "--output-dir", str(out), "--horizon", str(horizon), "--lookback", "20",
            "--min-train-sessions", "252", "--test-sessions", "21", "--alpha", "0.01",
            "--min-coverage", "0.5", "--expansion-threshold", "1.5", "--neighbors", "30",
            "--top-n", "10", "--feature-batch-size", "256"], source + [audit / "source_quality.json"], outputs,
            scripts("run_volatility_research.py") + code("volatility_research.py", "price_volume_factors.py",
                "fundamental_factors.py", "panel.py", "universe.py"))
    common = ["scripts/compare_volatility_research.py", "--h5-dir", str(report / "h5"),
              "--h20-dir", str(report / "h20"), "--input-dir", str(input_dir)]
    for name, flag, boundary in [("comparison", "--evaluation-start", EVALUATION_START),
                                  ("baseline_period", "--evaluation-end", "2024-12-02")]:
        out = report / name
        yield Stage(name, common + ["--output-dir", str(out), flag, boundary], source[:3] + run_outputs,
            [out / x for x in ("comparison_manifest.json", "common_metrics_summary.csv", "common_metrics_by_date.csv", "comparison.png")],
            scripts("compare_volatility_research.py") + code("volatility_research.py", "panel.py"))
    for horizon in (5, 20):
        predictions = report / f"h{horizon}/walk_forward_predictions.csv"
        output = report / f"interpretation/selection_sizes_h{horizon}.json"
        yield Stage(f"selections_h{horizon}", ["scripts/summarize_volatility_selections.py",
            "--predictions", str(predictions), "--output", str(output), "--start", EVALUATION_START],
            [predictions], [output], scripts("summarize_volatility_selections.py"))
    yield Stage("bootstrap", ["scripts/bootstrap_volatility_comparison.py", "--comparison-dir", str(report / "comparison"),
        "--output", str(report / "bootstrap_intervals.json"), "--block-lengths", "20", "60", "--replicates", "2000", "--seed", "20261201"],
        [report / "comparison/common_metrics_by_date.csv"], [report / "bootstrap_intervals.json"],
        scripts("bootstrap_volatility_comparison.py"))
    previous_outputs = [report / f"interpretation/previous_rank_followthrough.{extension}" for extension in ("json", "csv")]
    old_rank_inputs = [baseline_report / f"h{horizon}/{name}" for horizon in (5, 20)
                      for name in ("latest_research_ranking.csv", "experiment_manifest.json")]
    yield Stage("previous_rank_followthrough", ["scripts/check_previous_volatility_rankings.py",
        "--input-dir", str(input_dir), "--baseline-report-dir", str(baseline_report),
        "--provenance", str(report / "run_provenance.json"), "--output-dir", str(report / "interpretation")],
        source + old_rank_inputs, previous_outputs,
        scripts("check_previous_volatility_rankings.py") + code("volatility_research.py", "panel.py"))


def validate_stage(stage):
    for path in stage.outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Stage {stage.name} has a missing or empty artifact: {path.name}")
    record = read_json(stage.outputs[0])
    if stage.name == "collection":
        if (record.get("artifact_scope") != "research_source_data_only"
                or record.get("params", {}).get("start") != START
                or record.get("params", {}).get("end") != END
                or record.get("params", {}).get("ambiguous_fundamentals") != "drop"
                or record.get("n_dates") != 1988 or record.get("n_daily_rows", 0) <= 0):
            raise ValueError("Source summary does not match the fixed extension experiment")
    elif stage.name == "source_audit":
        if record.get("status") != "AUDIT_COMPLETE" or record.get("errors"):
            raise ValueError("Source audit did not pass")
    elif stage.name in {"h5", "h20"}:
        if (record.get("horizon") != int(stage.name[1:]) or record.get("as_of") != END
                or any(record.get(k) != v for k, v in SETTINGS.items())):
            raise ValueError("Research manifest does not match the fixed settings")
    elif stage.name in {"comparison", "baseline_period"}:
        window = record.get("evaluation_window", {})
        key, expected = (("requested_start_inclusive", EVALUATION_START) if stage.name == "comparison"
                         else ("requested_end_inclusive", "2024-12-02"))
        if (record.get("status") != "COMPLETE_DESCRIPTIVE_COMPARISON" or window.get(key) != expected
                or record.get("calendar_audit", {}).get("status") != "verified"):
            raise ValueError("Comparison manifest or calendar validation failed")
    elif stage.name.startswith("selections_"):
        if record.get("evaluated_dates", 0) <= 0 or record.get("first_date", "") < EVALUATION_START:
            raise ValueError("Selection summary does not cover the requested evaluation period")
    elif stage.name == "bootstrap":
        if record.get("status") != "COMPLETE_EXPLORATORY_PAIRED_BLOCK_INTERVALS" or record.get("seed") != 20261201:
            raise ValueError("Bootstrap did not finish with the registered settings")
    elif stage.name == "previous_rank_followthrough":
        provenance = read_json(stage.arguments[stage.arguments.index("--provenance") + 1])
        registration = provenance["previous_rank_followthrough"]
        if (record.get("status") != "COMPLETE_PREVIOUS_RANK_FOLLOWTHROUGH"
                or record.get("signal_date") != registration["signal_date"]
                or record.get("registered_ranking_sha256") != registration["ranking_sha256"]
                or any(record.get(name) != provenance["parameters"][name]
                       for name in ("lookback", "expansion_threshold"))):
            raise ValueError("Previous-ranking diagnostic disagrees with its registered selection")


def can_reuse(stage, previous, signature):
    if previous.get("status") != "COMPLETE" or previous.get("returncode") != 0 or previous.get("signature") != signature:
        return False
    try:
        validate_stage(stage)
        return fingerprints(stage.outputs) == previous.get("outputs")
    except (OSError, ValueError, KeyError):
        return False


def execute(args):
    report = Path(args.report_dir).resolve()
    report.mkdir(parents=True, exist_ok=True)
    state_path, provenance_path = report / "resume_state.json", report / "run_provenance.json"
    state = read_json(state_path) if state_path.exists() else {"stages": {}}
    provenance = read_json(provenance_path) if provenance_path.exists() else {}
    runtime = report / ".runtime"
    runtime.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               TMPDIR=str(runtime), MPLCONFIGDIR=str(runtime / "matplotlib"), PYTHONUNBUFFERED="1")

    def stamp(status, **details):
        if status not in {"FAILED", "INTERRUPTED", "STOPPED_MEMORY_GUARD"}:
            state.pop("failed_stage", None)
            provenance.pop("failed_stage", None)
        state.update(status=status, updated_utc=utcnow(), **details)
        write_json(state_path, state)
        provenance.update(status=status, updated_utc=state["updated_utc"],
                          memory_resume=dict(state_file=str(state_path), max_job_rss_gib=args.max_rss_gib,
                              min_system_available_mib=args.min_available_mib, blas_threads=1), **details)
        write_json(provenance_path, provenance)
        print(f"[{state['updated_utc']}] {status}", flush=True)

    with (report / ".resume.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another extension resume runner holds the lock") from None
        try:
            for stage in stages(Path(args.input_dir).resolve(), report, Path(args.cache_dir).resolve(),
                                Path(args.baseline_dir).resolve(), getattr(args, "baseline_report_dir", None)):
                signature = stage.signature()
                previous = state["stages"].get(stage.name, {})
                if can_reuse(stage, previous, signature):
                    print(f"Reusing verified completed stage: {stage.name}", flush=True)
                else:
                    # A completed source summary is never overwritten silently.
                    if stage.name == "collection" and stage.outputs[0].exists():
                        raise ValueError("Existing completed source has no matching resume checkpoint; inspect it before adopting or rebuilding")
                    attempt = len(previous.get("attempts", [])) + 1
                    log = report / f"{stage.name}.resume-{attempt}.log"
                    timing = report / f"{stage.name}.resume-{attempt}.time.txt"
                    while log.exists() or timing.exists():
                        attempt += 1
                        log = report / f"{stage.name}.resume-{attempt}.log"
                        timing = report / f"{stage.name}.resume-{attempt}.time.txt"
                    entry = dict(status="RUNNING", signature=signature, started_utc=utcnow(),
                                 log=str(log), timing=str(timing), attempts=previous.get("attempts", []))
                    state["stages"][stage.name] = entry
                    stamp(stage.name.upper(), active_stage=stage.name)
                    stage_env = credential_environment(env) if stage.name == "collection" else env
                    result = supervise([args.python, "-u", *stage.arguments], log, timing, stage_env,
                        int(args.max_rss_gib * 1024 ** 2), int(args.min_available_mib * 1024), args.poll_seconds)
                    entry.update(result, finished_utc=utcnow())
                    entry["attempts"].append(dict(result, log=str(log), timing=str(timing)))
                    if result["returncode"]:
                        entry["status"] = "FAILED"
                        stamp("STOPPED_MEMORY_GUARD" if result["guard_reason"] else "FAILED", failed_stage=stage.name)
                        return result["returncode"]
                    validate_stage(stage)
                    entry.update(status="COMPLETE", outputs=fingerprints(stage.outputs))
                    stamp(stage.name.upper() + "_COMPLETE", active_stage=None)
                if args.stop_after == stage.name:
                    stamp("CHECKPOINT_READY", active_stage=None, checkpoint_stage=stage.name)
                    return 0
            stamp("OUTPUTS_READY_FOR_REVIEW", active_stage=None)
            return 0
        except (KeyboardInterrupt, Exception) as exc:
            name = state.get("active_stage")
            if name and name in state["stages"]:
                state["stages"][name]["status"] = "FAILED"
            # Known diagnostics are secret-free; arbitrary subprocess diagnostics live only in logs.
            stamp("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", failed_stage=name)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/processed_wrds_2019_2026")
    parser.add_argument("--cache-dir", default="data/cache_wrds_2026_extension")
    parser.add_argument("--baseline-dir", default="data/processed_wrds")
    parser.add_argument("--baseline-report-dir", default="reports/volatility")
    parser.add_argument("--report-dir", default="reports/volatility_2025_2026")
    parser.add_argument("--python", default=str(ROOT / ".venv/bin/python"))
    parser.add_argument("--max-rss-gib", type=float, default=5.0)
    parser.add_argument("--min-available-mib", type=float, default=700)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--stop-after", choices=["collection", "source_audit", "h5", "h20", "comparison", "baseline_period", "selections_h5", "selections_h20", "bootstrap", "previous_rank_followthrough"])
    args = parser.parse_args()
    if min(args.max_rss_gib, args.min_available_mib, args.poll_seconds) <= 0:
        parser.error("Memory limits and polling interval must be positive")
    try:
        return execute(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Extension resume failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
