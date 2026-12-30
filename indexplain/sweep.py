"""Parameter sweeps: one workload, a matrix of cluster configs, one verdict.

"How much heap does this workload need?" and "does ZGC help here?" are the
questions a lab exists to answer. A sweep runs the identical seeded workload
against every combination in a config matrix — each cell gets a fresh cluster
(up -> collection -> index -> load -> tear down) so cells can't contaminate
each other — and produces a comparison matrix with the best cell per metric
highlighted.

Those clusters are the sweep's own, with their own Docker project, folder and
ports, so the lab cluster you are working with is never replaced or removed.
A cluster that fails is recorded as the result of its cell, and the rest of
the matrix still runs.

    collection: products
    base:    { engine: solr, solr_nodes: 2 }
    matrix:
      heap: ["512m", "1g", "2g"]
      gc_tune: ["", "-XX:+UseZGC"]
    workload:
      gen:  { profile: profiles/default.yaml, count: 50k, seed: 42 }
      load: { rps: 50, duration: 60, ramp: 10 }
    report: heap-sweep

Six cells here = six cluster lifecycles; sweeps are minutes-per-cell affairs
by design. The generated dataset is built once and reused across cells.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import yaml

from . import cluster as cl
from . import datagen, gates, indexer, loadtest

_SWEEPABLE = ("heap", "gc_tune", "solr_opts", "solr_version", "solr_nodes", "engine")

# Docker tells clusters apart by project name, so these keep a sweep's cluster
# and the lab's from ever being taken for one another.
PROJECT = "indexplain-sweep"
BASE_PORT = 18983

# How a step ends when its cluster didn't start or didn't answer. Any other
# error is a mistake in the sweep itself, which every cell would repeat.
_CLUSTER_FAILURES = (SystemExit, subprocess.CalledProcessError, httpx.HTTPError)


def load_sweep(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for section in ("collection", "matrix", "workload"):
        if section not in cfg:
            sys.exit(f"indexplain: sweep {path} needs a '{section}' section")
    if "load" not in cfg["workload"]:
        sys.exit("indexplain: sweep workload needs a 'load' section")
    for key, values in cfg["matrix"].items():
        if key not in _SWEEPABLE:
            sys.exit(f"indexplain: can't sweep '{key}' — sweepable: {', '.join(_SWEEPABLE)}")
        if not isinstance(values, list) or not values:
            sys.exit(f"indexplain: matrix '{key}' must be a non-empty list")
    # a mistake in the load settings should stop the sweep here, and not look
    # like a cluster that failed, once per cell
    load = cfg["workload"]["load"]
    gates.parse_duration(load.get("duration", 60))
    gates.parse_duration(load.get("ramp", 0))
    loadtest.load_queries(load.get("queries"))
    if load.get("index_profile"):
        datagen.load_profile(load["index_profile"])
    return cfg


def cells(cfg: dict) -> list[dict]:
    """Cartesian product of the matrix, each cell a {param: value} dict."""
    keys = list(cfg["matrix"])
    return [dict(zip(keys, combo, strict=True))
            for combo in itertools.product(*(cfg["matrix"][k] for k in keys))]


def cell_name(cell: dict) -> str:
    return ", ".join(f"{k}={v if v != '' else 'default'}" for k, v in cell.items())


def _workdir() -> Path:
    return cl.WORKDIR / "sweep"


def cluster_left() -> bool:
    """Whether a sweep's cluster is here: in use, or left by a sweep that was
    stopped before it could tidy up."""
    return (_workdir() / "docker-compose.yml").exists()


def remove_cluster() -> None:
    if not cluster_left():
        return
    try:
        cl.down(volumes=True, workdir=_workdir())
    except subprocess.CalledProcessError:
        sys.exit("indexplain: Docker could not remove the sweep's cluster (its message is above). "
                 "`indexplain down --sweep` tries again")
    (_workdir() / "docker-compose.yml").unlink()


def _default_ops() -> dict:
    """Real implementations; sweeps in tests inject fakes with this shape."""
    def up(spec):
        cl.up(spec, workdir=_workdir())

    def down(spec):
        remove_cluster()

    def create(spec, collection):
        cl.create_collection(spec, collection,
                             shards=spec.solr_nodes, replicas=1)

    def index(spec, collection, data_path, threads):
        return asyncio.run(indexer.index_file(
            spec.base_url(), collection, data_path,
            threads=threads, engine=spec.engine))

    def load(spec, collection, load_cfg, seed):
        return asyncio.run(loadtest.run_load(
            spec.base_url(), collection,
            rps=float(load_cfg["rps"]),
            duration=gates.parse_duration(load_cfg.get("duration", 60)),
            ramp=gates.parse_duration(load_cfg.get("ramp", 0)),
            queries_path=load_cfg.get("queries"),
            index_rps=float(load_cfg.get("index_rps", 0)),
            index_profile=load_cfg.get("index_profile"),
            seed=seed, engine=spec.engine))

    return {"up": up, "down": down, "create": create, "index": index, "load": load}


def run_sweep(cfg: dict, ops: dict | None = None, log: Callable = print,
              save: Callable | None = None) -> list[dict]:
    """Returns [{cell, name, metrics, index_docs_per_s}] in matrix order. A cell
    whose cluster failed has no metrics (None) and an `error` instead.

    `save` gets the results so far after every cell, so that hours of work
    don't depend on the last one."""
    ops = ops or _default_ops()
    base = cfg.get("base", {})
    workload = cfg["workload"]
    seed = workload.get("gen", {}).get("seed", cfg.get("seed"))

    data_path = None
    if "gen" in workload:
        g = workload["gen"]
        data_path = Path(".indexplain-sweep-data.jsonl")
        n = datagen.generate_to_file(g["profile"], gates.parse_count(g.get("count", 10_000)),
                                     data_path, seed)
        log(f"sweep: generated {n} docs once, reused for every cell")

    all_cells = cells(cfg)
    log(f"sweep: {len(all_cells)} cell(s)")
    results = []
    for i, cell in enumerate(all_cells, 1):
        name = cell_name(cell)
        spec = cl.ClusterSpec(**{"base_port": BASE_PORT, **base, **cell,
                                 "project_name": PROJECT})
        log(f"\n[{i}/{len(all_cells)}] {name}")
        t0 = time.time()
        try:
            outcome = _run_cell(spec, cfg, data_path, seed, ops, log)
            results.append({"cell": cell, "name": name, **outcome,
                            "cell_wall_s": round(time.time() - t0, 1)})
            if save:
                save(results)
        finally:
            ops["down"](spec)
    return results


def _run_cell(spec, cfg: dict, data_path: Path | None, seed, ops: dict, log: Callable) -> dict:
    """Start this cell's cluster, fill it, load it and measure. A cluster that
    fails on the way is a result as well."""
    collection, workload = cfg["collection"], cfg["workload"]
    docs_per_s = None
    try:
        ops["up"](spec)
        ops["create"](spec, collection)
        if data_path:
            stats = ops["index"](spec, collection, data_path,
                                 workload.get("index_threads", 4))
            elapsed = max(time.time() - stats.started, 1e-9)
            docs_per_s = round(stats.docs / elapsed, 0)
            log(f"  indexed {stats.docs} docs ({docs_per_s:.0f}/s)")
        result = ops["load"](spec, collection, workload["load"], seed)
    except _CLUSTER_FAILURES as e:
        reason = _reason(e)
        log(f"  failed: {reason}")
        return {"metrics": None, "index_docs_per_s": None, "error": reason}
    metrics = gates.result_metrics(result)
    log(f"  p50 {metrics['p50_ms']}ms  p99 {metrics['p99_ms']}ms  "
        f"errors {metrics['errors']}")
    return {"metrics": metrics, "index_docs_per_s": docs_per_s}


def _reason(e: BaseException) -> str:
    """Why a cell failed, short enough for a table."""
    if isinstance(e, subprocess.CalledProcessError):
        return f"Docker exited with code {e.returncode} (its message is in the terminal)"
    text = str(e).removeprefix("indexplain: ") or type(e).__name__
    return " ".join(text.split())[:300]


def save_sweep(results: list[dict], cfg: dict, base: str | Path) -> tuple[Path, Path]:
    from . import report as rp

    base = Path(base)
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps({"matrix": cfg["matrix"], "results": results}, indent=2))
    html_path = base.with_suffix(".html")
    rp.html_sweep(results, html_path, total=len(cells(cfg)))
    return json_path, html_path
