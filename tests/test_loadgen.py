import csv
import json
import subprocess
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
from conftest import make_config

from loadgen.run import CSV_COLUMNS, RunSpec, run_load, split_evenly, write_results
from loadgen.workload import (
    UniformKeys,
    ZipfianKeys,
    client_rng,
    key_name,
    make_key_dist,
    make_value,
    op_stream,
    write_id_of,
)
from minidynamo.node import Node

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ workload


def take(stream, n):
    return list(islice(stream, n))


def test_same_seed_same_ops():
    keys = make_key_dist("zipf", 10_000, seed=7)
    a = take(op_stream("A", keys, seed=7, client_idx=3), 2000)
    b = take(op_stream("A", make_key_dist("zipf", 10_000, seed=7), seed=7, client_idx=3), 2000)
    assert a == b


def test_clients_and_seeds_differ():
    keys = make_key_dist("zipf", 10_000, seed=7)
    base = take(op_stream("A", keys, 7, 0), 500)
    assert take(op_stream("A", keys, 7, 1), 500) != base
    assert take(op_stream("A", make_key_dist("zipf", 10_000, seed=8), 8, 0), 500) != base


def test_value_size_does_not_change_key_sequence():
    keys = make_key_dist("zipf", 1000, seed=1)
    small = [(o.kind, o.key) for o in take(op_stream("A", keys, 1, 0, value_size=100), 1000)]
    big = [(o.kind, o.key) for o in take(op_stream("A", keys, 1, 0, value_size=1024), 1000)]
    assert small == big


@pytest.mark.parametrize("workload,expected", [("A", 0.50), ("B", 0.95)])
def test_read_fraction(workload, expected):
    ops = take(op_stream(workload, UniformKeys(10_000), 1, 0), 20_000)
    reads = sum(o.kind == "GET" for o in ops) / len(ops)
    assert reads == pytest.approx(expected, abs=0.015)


def test_puts_carry_1kb_values_with_unique_write_ids():
    ops = [o for o in take(op_stream("A", UniformKeys(100), 1, 4), 2000) if o.kind == "PUT"]
    assert all(len(o.value.encode()) == 1024 for o in ops)
    assert all(write_id_of(o.value) == o.write_id for o in ops)
    assert all(o.write_id.startswith("c4-") for o in ops)
    assert len({o.write_id for o in ops}) == len(ops)
    assert all(o.value is None for o in take(op_stream("B", UniformKeys(100), 1, 0), 100) if o.kind == "GET")


def test_make_value():
    v = make_value("load-5", 1024, np.random.default_rng(0))
    assert len(v) == 1024 and v.isascii() and write_id_of(v) == "load-5"


def test_keys_in_range():
    for dist in (UniformKeys(10_000), ZipfianKeys(10_000)):
        s = dist.sample(np.random.default_rng(0), 50_000)
        assert s.min() >= 0 and s.max() < 10_000


def test_zipf_is_skewed_and_uniform_is_not():
    rng = np.random.default_rng(0)
    n = 200_000

    def top1pct_share(samples):
        counts = np.sort(np.bincount(samples, minlength=10_000))[::-1]
        return counts[:100].sum() / n

    zipf_share = top1pct_share(ZipfianKeys(10_000, 0.99).sample(rng, n))
    uniform_share = top1pct_share(UniformKeys(10_000).sample(rng, n))
    assert zipf_share > 0.45  # analytic value for theta=0.99 is about 0.53
    assert uniform_share < 0.02


def test_zipf_matches_its_distribution():
    z = ZipfianKeys(10_000, 0.99, seed=3)
    s = z.sample(np.random.default_rng(1), 200_000)
    hottest = z.rank_to_key[0]
    assert np.mean(s == hottest) == pytest.approx(z.probs[0], rel=0.05)


def test_zipf_scramble_is_seeded_permutation():
    a, b, c = ZipfianKeys(1000, seed=1), ZipfianKeys(1000, seed=1), ZipfianKeys(1000, seed=2)
    assert np.array_equal(a.rank_to_key, b.rank_to_key)
    assert not np.array_equal(a.rank_to_key, c.rank_to_key)
    assert sorted(a.rank_to_key) == list(range(1000))


def test_bad_inputs():
    with pytest.raises(ValueError):
        make_key_dist("pareto", 10, 0)
    with pytest.raises(ValueError):
        next(op_stream("Z", UniformKeys(10), 0, 0))
    with pytest.raises(ValueError):
        RunSpec(ops=None, duration=None).validate()
    with pytest.raises(ValueError):
        RunSpec(ops=10, duration=1.0).validate()


def test_split_evenly():
    assert split_evenly(10, 3) == [4, 3, 3]
    assert sum(split_evenly(10_000, 7)) == 10_000


def test_key_name():
    assert key_name(42) == "user42"


# ------------------------------------------------------- runs on a cluster


@pytest.fixture
async def cluster5():
    cfg = make_config(5, N=3, R=2, W=2)
    nodes = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in nodes.values():
        await n.start()
    yield cfg, nodes
    for n in nodes.values():
        await n.stop()


async def test_run_logs_one_row_per_request(cluster5, tmp_path):
    cfg, nodes = cluster5
    spec = RunSpec(workload="A", dist="zipf", clients=4, ops=401, num_keys=200, seed=5)
    result = await run_load(cfg, spec)

    assert len(result.rows) == 401
    assert all(r["ok"] == 1 for r in result.rows)
    assert {r["op"] for r in result.rows} == {"GET", "PUT"}
    assert {(r["n"], r["r"], r["w"]) for r in result.rows} == {(3, 2, 2)}
    assert {r["coordinator"] for r in result.rows} == set(cfg.node_ids)
    # Per-client sequence numbers are contiguous.
    by_client = Counter(r["client_id"] for r in result.rows)
    assert sorted(by_client.values()) == [100, 100, 100, 101]
    # Load phase wrote every key, so every GET finds a value with a write id.
    assert result.meta["load_phase"] == {"ok": 200, "failed": 0}
    gets = [r for r in result.rows if r["op"] == "GET"]
    assert all(r["num_versions"] >= 1 and r["write_ids"] for r in gets)
    assert all(r["write_ids"].startswith("c") for r in result.rows if r["op"] == "PUT")
    assert all(r["latency_ms"] >= 0 and r["end_ms"] >= r["start_ms"] for r in result.rows)

    csv_path, meta_path = write_results(result, tmp_path / "out.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        assert len(list(reader)) == 401
    meta = json.loads(meta_path.read_text())
    assert meta["run_id"] == "A_zipf_c4_n3r2w2_s5"
    assert meta["spec"]["seed"] == 5
    assert meta["summary"]["success_rate"] == 1.0
    assert meta["summary"]["requests"] == 401
    assert {"get_p50_ms", "get_p99_ms", "put_p50_ms", "put_p99_ms"} <= set(meta["summary"])


async def test_same_seed_issues_same_requests(cluster5):
    cfg, _ = cluster5
    spec = dict(workload="B", dist="zipf", clients=3, ops=150, num_keys=100, seed=9, load=False)
    a = await run_load(cfg, RunSpec(**spec))
    b = await run_load(cfg, RunSpec(**spec))

    def ident(rows):
        return sorted((r["client_id"], r["seq"], r["op"], r["key"], r["coordinator"]) for r in rows)

    assert ident(a.rows) == ident(b.rows)


async def test_failed_requests_are_logged(cluster5):
    cfg, nodes = cluster5
    await nodes["n5"].stop()  # requests coordinated by n5 fail
    result = await run_load(cfg, RunSpec(clients=4, ops=200, num_keys=100, seed=1, load=False))
    # Keys were never loaded, so some GETs are NOT_FOUND: served, not failed.
    failed = [r for r in result.rows if not r["ok"] and r["error"] != "NOT_FOUND"]
    assert failed and all(r["coordinator"] == "n5" and r["error"] == "UNREACHABLE" for r in failed)
    assert result.meta["summary"]["not_found"] > 0
    assert len(result.rows) == 200
    assert 0 < result.meta["summary"]["success_rate"] < 1
    assert result.meta["summary"]["errors"] == {"UNREACHABLE": len(failed)}


async def test_duration_and_warmup(cluster5):
    cfg, _ = cluster5
    spec = RunSpec(clients=2, ops=None, duration=0.6, warmup=0.2, num_keys=50, seed=1, load=False)
    result = await run_load(cfg, spec)
    phases = Counter(r["phase"] for r in result.rows)
    assert phases["warmup"] > 0 and phases["measure"] > 0
    assert all(r["start_ms"] < 200 for r in result.rows if r["phase"] == "warmup")
    assert max(r["start_ms"] for r in result.rows) < 610  # deadline is checked just before start
    assert result.meta["summary"]["requests"] == phases["measure"]


async def test_round_robin_coordinators(cluster5):
    cfg, _ = cluster5
    result = await run_load(cfg, RunSpec(clients=1, ops=10, num_keys=20, coordinator="round-robin", load=False))
    assert [r["coordinator"] for r in sorted(result.rows, key=lambda r: r["seq"])] == cfg.node_ids * 2


def test_cli_end_to_end(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    cfg_path = tmp_path / "cluster.json"
    cfg.to_file(cfg_path)
    out = tmp_path / "run.csv"
    proc = subprocess.run(
        [sys.executable, "-m", "loadgen.run", "--config", str(cfg_path), "--start-cluster", "--nrw", "3,1,1",
         "--workload", "B", "--dist", "uniform", "--clients", "3", "--ops", "120", "--num-keys", "60",
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 120
    assert {(r["n"], r["r"], r["w"]) for r in rows} == {("3", "1", "1")}
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["cluster"]["R"] == 1 and meta["git_commit"]
