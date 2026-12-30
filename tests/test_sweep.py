"""Sweep tests: validation, cell expansion, lifecycle ordering, matrix report."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from indexplain import cluster as cl
from indexplain import sweep as sw
from indexplain.cli import main
from indexplain.loadtest import LoadResult, RequestRecord
from indexplain.sweep import cell_name, cells, load_sweep, run_sweep, save_sweep

SWEEP_YAML = """
collection: c
base: {engine: solr, solr_nodes: 1}
matrix:
  heap: ["512m", "1g"]
  gc_tune: ["", "-XX:+UseZGC"]
workload:
  gen: {profile: %s, count: 100, seed: 7}
  load: {rps: 20, duration: 5}
"""


def _cfg(tmp_path):
    profile = tmp_path / "p.yaml"
    profile.write_text("fields:\n  id: {type: id}\n  t: {type: text}\n")
    p = tmp_path / "sweep.yaml"
    p.write_text(SWEEP_YAML % profile)
    return load_sweep(p)


def test_sweep_validation(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg["matrix"]["heap"] == ["512m", "1g"]
    bad = tmp_path / "bad.yaml"
    bad.write_text("collection: c\nmatrix: {rps: [1,2]}\nworkload: {load: {rps: 1}}\n")
    with pytest.raises(SystemExit):  # rps isn't a cluster knob
        load_sweep(bad)
    bad.write_text("collection: c\nmatrix: {heap: []}\nworkload: {load: {rps: 1}}\n")
    with pytest.raises(SystemExit):  # empty list
        load_sweep(bad)


def test_cells_product_and_names(tmp_path):
    cfg = _cfg(tmp_path)
    cs = cells(cfg)
    assert len(cs) == 4
    assert cs[0] == {"heap": "512m", "gc_tune": ""}
    assert cell_name(cs[0]) == "heap=512m, gc_tune=default"
    assert cell_name(cs[3]) == "heap=1g, gc_tune=-XX:+UseZGC"


def _fake_result(p99: float) -> LoadResult:
    r = LoadResult(target_rps=20)
    r.records = [RequestRecord(i * 0.05, p99 - 5 + (i % 3) * 5, 200, "q", True)
                 for i in range(100)]
    r.duration = 5.0
    return r


def test_run_sweep_lifecycle_and_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    calls: list[tuple] = []
    p99_by_heap = {"512m": 200.0, "1g": 40.0}

    class FakeStats:
        docs, started = 100, 0.0

    ops = {
        "up": lambda spec: calls.append(("up", spec.heap, spec.gc_tune)),
        "down": lambda spec: calls.append(("down", spec.heap, spec.gc_tune)),
        "create": lambda spec, coll: calls.append(("create", coll)),
        "index": lambda spec, coll, path, threads: (calls.append(("index",)), FakeStats())[1],
        "load": lambda spec, coll, lc, seed: _fake_result(p99_by_heap[spec.heap]),
    }
    results = run_sweep(cfg, ops=ops, log=lambda *_: None)

    assert len(results) == 4
    # every cell: up -> create -> index -> (load) -> down, strictly per cell
    seq = [c[0] for c in calls]
    assert seq == ["up", "create", "index", "down"] * 4
    # cells carry the right config through to the spec
    ups = [c for c in calls if c[0] == "up"]
    assert ups[0] == ("up", "512m", "") and ups[3] == ("up", "1g", "-XX:+UseZGC")
    # metrics flow through
    assert results[0]["metrics"]["p99_ms"] == pytest.approx(200, abs=6)
    assert results[2]["metrics"]["p99_ms"] == pytest.approx(40, abs=6)


def test_run_sweep_down_even_on_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    calls = []
    ops = {
        "up": lambda spec: calls.append("up"),
        "down": lambda spec: calls.append("down"),
        "create": lambda spec, coll: (_ for _ in ()).throw(RuntimeError("boom")),
        "index": None, "load": None,
    }
    with pytest.raises(RuntimeError):
        run_sweep(cfg, ops=ops, log=lambda *_: None)
    assert calls == ["up", "down"]  # teardown ran despite the failure


def test_save_sweep_matrix_html(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    results = [
        {"cell": {"heap": "512m"}, "name": "heap=512m", "index_docs_per_s": 900.0,
         "metrics": {"requests": 100, "errors": 2, "dropped": 0, "achieved_rps": 19.0,
                     "p50_ms": 30.0, "p90_ms": 90.0, "p99_ms": 200.0, "p999_ms": 210.0}},
        {"cell": {"heap": "1g"}, "name": "heap=1g", "index_docs_per_s": 1500.0,
         "metrics": {"requests": 100, "errors": 0, "dropped": 0, "achieved_rps": 20.0,
                     "p50_ms": 10.0, "p90_ms": 20.0, "p99_ms": 40.0, "p999_ms": 45.0}},
    ]
    json_path, html_path = save_sweep(results, cfg, tmp_path / "out")
    data = json.loads(json_path.read_text())
    assert len(data["results"]) == 2 and "matrix" in data
    html = html_path.read_text()
    assert "heap=512m" in html and "heap=1g" in html
    # best-per-column highlighting: 1g wins p99 (40), 512m must not be marked
    assert html.count("background:#dcefdc") >= 6  # p50/p90/p99/p999/errors/rps/idx for 1g
    row_1g = html.split("heap=1g")[1].split("</tr>")[0]
    assert row_1g.count("background:#dcefdc") >= 6
    row_512 = html.split("heap=512m")[1].split("</tr>")[0]
    # 512m ties on dropped=0 (ties count as best) but wins nothing else
    assert row_512.count("background:#dcefdc") == 1


# ------------------------------------------------- the lab's cluster is safe ---

class FakeDocker:
    """Remembers each command, with the compose file it was given."""

    def __init__(self):
        self.commands: list[tuple] = []        # (["up", "-d"], path, contents)
        self.fails: set[str] = set()           # {"up"}: starting a cluster fails

    def run(self, cmd, **_):
        _, _, _, path, *args = cmd             # docker compose -f <path> up -d
        self.commands.append((args, Path(path), yaml.safe_load(Path(path).read_text())))
        if args[0] in self.fails:
            raise subprocess.CalledProcessError(1, cmd)


@pytest.fixture
def docker(tmp_path, monkeypatch):
    """A lab cluster set up in ./.indexplain, and no real Docker."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cl, "WORKDIR", tmp_path / ".indexplain")
    cl.write_workdir(cl.ClusterSpec())
    fake = FakeDocker()
    monkeypatch.setattr(cl, "_compose_cmd", lambda: ["docker", "compose"])
    monkeypatch.setattr(cl.subprocess, "run", fake.run)
    monkeypatch.setattr(cl, "wait_healthy", lambda *a, **kw: None)
    return fake


def _ops(**replaced):
    """The real up and down, and a quick stand-in for the work in between."""
    class Stats:
        docs, started = 100, 0.0

    return {**sw._default_ops(), "create": lambda *a: None, "index": lambda *a: Stats(),
            "load": lambda *a: _fake_result(50.0), **replaced}


def _files(folder):
    return {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def test_a_sweep_never_touches_the_labs_cluster(tmp_path, docker):
    """It used to share the lab's project name and folder, so its first `up`
    replaced a running cluster, and its first `down -v` deleted it."""
    lab = cl.render_compose(cl.ClusterSpec())
    before = _files(cl.WORKDIR)
    run_sweep(_cfg(tmp_path), ops=_ops(), log=lambda *_: None)

    assert [args for args, _, _ in docker.commands] == [["up", "-d"], ["down", "-v"]] * 4
    taken = yaml.safe_load(lab)
    for _, path, compose in docker.commands:
        assert path.parent != cl.WORKDIR
        # nothing that Docker allows only once is used by both
        assert compose["name"] != taken["name"]
        assert compose["networks"]["indexplain"]["name"] != taken["networks"]["indexplain"]["name"]
        for name, service in compose["services"].items():
            assert service["container_name"] != taken["services"][name]["container_name"]
            assert not set(service.get("ports", [])) & set(taken["services"][name].get("ports", []))
    assert _files(cl.WORKDIR) == before
    assert not sw.cluster_left()


def test_a_sweep_file_cannot_ask_for_the_labs_project(tmp_path, docker):
    cfg = _cfg(tmp_path)
    cfg["base"].update(project_name="indexplain", base_port=8983)
    run_sweep(cfg, ops=_ops(), log=lambda *_: None)
    assert {compose["name"] for _, _, compose in docker.commands} == {sw.PROJECT}


def test_what_a_sweep_left_behind_can_be_removed(docker):
    cl.write_workdir(cl.ClusterSpec(project_name=sw.PROJECT), sw._workdir())
    before = _files(cl.WORKDIR)
    assert "indexplain down --sweep" in CliRunner().invoke(main, ["down"]).output
    assert [c["name"] for _, _, c in docker.commands] == ["indexplain"]

    assert CliRunner().invoke(main, ["down", "--sweep"]).exit_code == 0
    assert docker.commands[-1][0] == ["down", "-v"]
    assert docker.commands[-1][2]["name"] == sw.PROJECT
    assert _files(cl.WORKDIR) == before
    again = CliRunner().invoke(main, ["down", "--sweep"])
    assert again.exit_code != 0 and len(docker.commands) == 2


def test_a_second_sweep_does_not_take_over_the_first_ones_cluster(tmp_path, docker):
    _cfg(tmp_path)
    cl.write_workdir(cl.ClusterSpec(project_name=sw.PROJECT), sw._workdir())
    out = CliRunner().invoke(main, ["sweep", str(tmp_path / "sweep.yaml")], input="y\n")
    assert out.exit_code != 0 and docker.commands == []
    assert "indexplain down --sweep" in str(out.exception)


# ------------------------------------------------ one failure isn't the end ---

def test_a_cluster_that_fails_is_a_result_and_the_rest_still_run(tmp_path, docker):
    """`up` ends the program when a node doesn't become healthy. That used to
    end the sweep too, with every earlier result unsaved."""
    def up(spec):
        cl.up(spec, workdir=sw._workdir())
        if spec.heap == "512m" and spec.gc_tune:
            raise SystemExit("indexplain: nodes not healthy after 180s: [0]")

    saved = []
    results = run_sweep(_cfg(tmp_path), ops=_ops(up=up), log=lambda *_: None,
                        save=lambda results: saved.append(len(results)))
    assert [r["metrics"] is None for r in results] == [False, True, False, False]
    assert results[1]["error"] == "nodes not healthy after 180s: [0]"
    assert saved == [1, 2, 3, 4]
    # the failed cluster is taken down like the others
    assert [args[0] for args, _, _ in docker.commands] == ["up", "down"] * 4


def test_docker_failing_to_start_a_cluster_is_a_result_too(tmp_path, docker):
    docker.fails = {"up"}
    results = run_sweep(_cfg(tmp_path), ops=_ops(), log=lambda *_: None)
    assert len(results) == 4 and all("Docker exited with code 1" in r["error"] for r in results)


def test_a_cluster_that_cannot_be_removed_stops_the_sweep(tmp_path, docker):
    """The next cell would start on top of it. What was measured is kept, and
    the cluster can still be removed later."""
    docker.fails = {"down"}
    saved = []
    with pytest.raises(SystemExit, match="could not remove the sweep's cluster"):
        run_sweep(_cfg(tmp_path), ops=_ops(), log=lambda *_: None,
                  save=lambda results: saved.append(len(results)))
    assert saved == [1] and sw.cluster_left()


def test_the_command_saves_as_it_goes_and_reports_what_failed(tmp_path, docker, monkeypatch):
    _cfg(tmp_path)
    report = tmp_path / "sweep.html"
    reports = []                               # what the report said before each load

    def load(spec, *_):
        reports.append(report.read_text() if report.exists() else "")
        if spec.heap == "1g":
            raise SystemExit("indexplain: no answer from <solr1>")
        return _fake_result(50.0)

    ops = _ops(load=load)
    monkeypatch.setattr(sw, "_default_ops", lambda: ops)
    out = CliRunner().invoke(main, ["sweep", str(tmp_path / "sweep.yaml")], input="y\n")
    assert out.exit_code == 1
    assert "2 of 4 cell(s) failed: heap=1g, gc_tune=default; heap=1g" in out.output
    assert reports[0] == "" and "2 of 4 configuration(s)" in reports[2]
    assert "<p>4 configuration(s)" in report.read_text()
    assert report.read_text().count("failed: no answer from &lt;solr1&gt;") == 2


@pytest.mark.parametrize("load", ["duration: 2x", "ramp: soon", "queries: empty.yaml"])
def test_a_mistake_in_the_load_settings_is_found_before_any_cluster(tmp_path, monkeypatch, load):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty.yaml").write_text("queries: []\n")
    p = tmp_path / "sweep.yaml"
    p.write_text("collection: c\nmatrix: {heap: [1g]}\nworkload: {load: {rps: 1, " + load + "}}\n")
    with pytest.raises(SystemExit, match="indexplain: "):
        load_sweep(p)
