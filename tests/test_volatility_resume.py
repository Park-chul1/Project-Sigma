import json
import os
from pathlib import Path
import sys

import pytest

from scripts import resume_volatility_extension as runner


def test_credentials_resolve_escaped_file_without_exporting_password(tmp_path):
    path = tmp_path / "pgpass"
    path.write_text("# comment\nwrds-pgdata.wharton.upenn.edu:9737:wrds:research:sec\\:ret\n")
    original = {"PGPASSFILE": str(path)}
    resolved = runner.credential_environment(original)
    assert resolved == {**original, "WRDS_USERNAME": "research"}
    assert original == {"PGPASSFILE": str(path)}
    path.write_text(path.read_text() + "*:9737:wrds:second:another-secret\n")
    with pytest.raises(RuntimeError, match="unambiguous") as exc:
        runner.credential_environment(original)
    assert "secret" not in str(exc.value)


def test_supervisor_records_exit_and_preserves_unique_log(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "available_kib", lambda: 1_000_000)
    log, timing = tmp_path / "child.log", tmp_path / "child.time"
    result = runner.supervise([sys.executable, "-c", "print('finished'); raise SystemExit(7)"],
        log, timing, os.environ.copy(), 100_000, 100, .01)
    assert result["returncode"] == 7 and result["guard_reason"] is None
    assert log.read_text().strip() == "finished"
    assert "Maximum resident set size" in timing.read_text()
    with pytest.raises(FileExistsError):
        runner.supervise([sys.executable, "-c", "pass"], log, timing, os.environ.copy(), 100_000, 100, .01)
    assert log.read_text().strip() == "finished"


def test_memory_guard_stops_owned_process_group(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "available_kib", lambda: 1_000_000)
    monkeypatch.setattr(runner, "group_rss_kib", lambda group: 10_001)
    result = runner.supervise([sys.executable, "-c", "import time; time.sleep(30)"],
        tmp_path / "child.log", tmp_path / "child.time", os.environ.copy(), 10_000, 100, .01)
    assert result["returncode"] == 125
    assert result["guard_reason"] == "job_resident_memory_limit"
    assert result["peak_group_rss_kib"] == 10_001
    assert result["elapsed_seconds"] < 10


def test_low_available_memory_does_not_start_child(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "available_kib", lambda: 50)
    def forbidden(*args, **kwargs):
        pytest.fail("Child was started without the configured memory reserve")
    monkeypatch.setattr(runner.subprocess, "Popen", forbidden)
    result = runner.supervise(["never-run"], tmp_path / "child.log", tmp_path / "child.time",
                             {}, 100_000, 100, .01)
    assert result["returncode"] == 125
    assert result["guard_reason"] == "insufficient_system_available_memory_before_start"


def test_resume_requires_success_unchanged_inputs_outputs_and_valid_manifest(tmp_path):
    output, code, source = tmp_path / "result.json", tmp_path / "code.py", tmp_path / "input.csv"
    output.write_text(json.dumps({"status": "COMPLETE_EXPLORATORY_PAIRED_BLOCK_INTERVALS", "seed": 20261201}))
    code.write_text("print('example')")
    source.write_text("date,value\n2025-01-02,1\n")
    stage = runner.Stage("bootstrap", ["code.py"], [source], [output], [code])
    signature = stage.signature()
    completed = dict(status="COMPLETE", returncode=0, signature=signature,
                     outputs=runner.fingerprints(stage.outputs))
    assert runner.can_reuse(stage, completed, signature)
    assert not runner.can_reuse(stage, {**completed, "returncode": 1}, signature)
    assert not runner.can_reuse(stage, {**completed, "status": "RUNNING"}, signature)
    code.write_text("print('changed')")
    assert not runner.can_reuse(stage, completed, stage.signature())
    output.write_text(json.dumps({"status": "INCOMPLETE", "seed": 20261201}))
    changed = {**completed, "outputs": runner.fingerprints(stage.outputs)}
    assert not runner.can_reuse(stage, changed, signature)


def test_stage_order_and_original_experiment_settings(tmp_path):
    stages = list(runner.stages(tmp_path / "input", tmp_path / "report", tmp_path / "cache", tmp_path / "baseline"))
    assert [stage.name for stage in stages] == ["collection", "source_audit", "h5", "h20",
        "comparison", "baseline_period", "selections_h5", "selections_h20", "bootstrap", "previous_rank_followthrough"]
    assert "--stream-daily-bars" in stages[0].arguments
    assert stages[0].arguments[stages[0].arguments.index("--end") + 1] == "2026-11-27"
    assert stages[4].arguments[-2:] == ["--evaluation-start", "2025-01-01"]
    assert stages[5].arguments[-2:] == ["--evaluation-end", "2024-12-02"]
    assert stages[-2].arguments[-6:] == ["20", "60", "--replicates", "2000", "--seed", "20261201"]


def test_followthrough_signature_ignores_status_but_tracks_registered_inputs(tmp_path):
    provenance, output = tmp_path / "provenance.json", tmp_path / "result.json"
    registration = {"signal_date": "2024-12-31", "ranking_sha256": {"5": "h5", "20": "h20"}}
    parameters = {"lookback": 20, "expansion_threshold": 1.5}
    record = {"previous_rank_followthrough": registration, "parameters": parameters,
              "status": "PREVIOUS_RANK_FOLLOWTHROUGH", "updated_utc": "before"}
    runner.write_json(provenance, record)
    runner.write_json(output, dict(status="COMPLETE_PREVIOUS_RANK_FOLLOWTHROUGH",
        signal_date=registration["signal_date"], registered_ranking_sha256=registration["ranking_sha256"], **parameters))
    stage = runner.Stage("previous_rank_followthrough", ["--provenance", str(provenance)], [], [output], [])
    signature = stage.signature()
    completed = dict(status="COMPLETE", returncode=0, signature=signature,
                     outputs=runner.fingerprints(stage.outputs))
    record.update(status="OUTPUTS_READY_FOR_REVIEW", updated_utc="after", active_stage=None)
    runner.write_json(provenance, record)
    assert stage.signature() == signature
    assert runner.can_reuse(stage, completed, stage.signature())
    record["parameters"]["expansion_threshold"] = 2.0
    runner.write_json(provenance, record)
    assert stage.signature() != signature
    assert not runner.can_reuse(stage, completed, stage.signature())
    record["parameters"]["expansion_threshold"] = 1.5
    record["previous_rank_followthrough"]["ranking_sha256"]["20"] = "changed-selection"
    runner.write_json(provenance, record)
    assert stage.signature() != signature
    assert not runner.can_reuse(stage, completed, stage.signature())


def test_failed_stage_checkpoints_and_retains_provenance(tmp_path, monkeypatch):
    report = tmp_path / "report"
    report.mkdir()
    runner.write_json(report / "run_provenance.json", {"prespecified": {"horizon": 20}})
    stage = runner.Stage("fixture", [], [], [report / "unused.json"], [])
    monkeypatch.setattr(runner, "stages", lambda *args: [stage])
    monkeypatch.setattr(runner, "supervise", lambda *args: dict(returncode=125, guard_reason="job_resident_memory_limit", peak_group_rss_kib=123))
    args = runner.argparse.Namespace(report_dir=str(report), input_dir=str(tmp_path / "input"),
        cache_dir=str(tmp_path / "cache"), baseline_dir=str(tmp_path / "baseline"),
        max_rss_gib=5, min_available_mib=700, python=sys.executable, poll_seconds=.01, stop_after=None)
    assert runner.execute(args) == 125
    state = runner.read_json(report / "resume_state.json")
    assert state["status"] == "STOPPED_MEMORY_GUARD"
    assert state["stages"]["fixture"]["status"] == "FAILED"
    assert runner.read_json(report / "run_provenance.json")["prespecified"] == {"horizon": 20}
