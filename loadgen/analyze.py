"""Stale-read and timed-out write analysis for MiniDynamo loadgen logs.

With per-key serialized writes, every confirmed PUT on a key ``k`` establishes a
strict causal order of versions:
    load-<i>  ->  write_1  ->  write_2  -> ...

A PUT that fails or times out (``ok == 0``) is NOT rolled back by Dynamo and may
still have been applied on a subset of replicas. We therefore track:
  - ``timed_out_writes``: measured PUT requests that failed with TIMEOUT (and
    ``failed_writes`` for all non-ok PUTs).
  - ``reads_of_timed_out_writes``: measured GETs whose returned write_ids include
    a write_id from an unconfirmed/timed-out PUT (tracked separately from stale
    reads of confirmed writes).
  - ``stale_reads``: measured GETs that returned only confirmed write_ids
    strictly older than the latest confirmed PUT that finished at or before the
    GET started (``put.end_ms <= get.start_ms``).
  - ``stale_read_rate``: ``stale_reads / reads_evaluated``.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from minidynamo import protocol as P


@dataclass(frozen=True)
class ConfirmedWrite:
    write_id: str
    seq_order: int
    start_ms: float
    end_ms: float


def _key_index(key: str) -> int | None:
    if key.startswith("user") and key[4:].isdigit():
        return int(key[4:])
    return None


def analyze_staleness(
    rows: Iterable[dict[str, Any]],
    *,
    phase: str = "measure",
    assumed_loaded: bool = True,
) -> dict[str, Any]:
    """Compute stale-read and timed-out-write metrics from request log rows."""
    all_rows = list(rows)

    # Per-key history of confirmed writes and unconfirmed (failed/timed-out) write IDs.
    confirmed_by_key: dict[str, list[ConfirmedWrite]] = defaultdict(list)
    confirmed_rank: dict[tuple[str, str], int] = {}
    unconfirmed_ids: dict[str, set[str]] = defaultdict(set)
    timed_out_ids: dict[str, set[str]] = defaultdict(set)

    # Seed initial load-<idx> writes if keys were preloaded before t=0.
    if assumed_loaded:
        keys_seen = {str(r["key"]) for r in all_rows}
        for k in keys_seen:
            idx = _key_index(k)
            if idx is not None:
                wid = f"load-{idx}"
                cw = ConfirmedWrite(write_id=wid, seq_order=0, start_ms=-1.0, end_ms=-1.0)
                confirmed_by_key[k].append(cw)
                confirmed_rank[(k, wid)] = 0

    # Collect all PUTs across warmup and measure phases in chronological order.
    puts = [r for r in all_rows if r["op"] == "PUT"]
    puts.sort(key=lambda r: (float(r["start_ms"]), float(r["end_ms"])))

    for r in puts:
        k = str(r["key"])
        wid = str(r.get("write_ids") or "")
        if not wid:
            continue
        ok = int(r["ok"]) == 1
        start_ms = float(r["start_ms"])
        end_ms = float(r["end_ms"])
        if ok:
            order = len(confirmed_by_key[k])
            cw = ConfirmedWrite(write_id=wid, seq_order=order, start_ms=start_ms, end_ms=end_ms)
            confirmed_by_key[k].append(cw)
            confirmed_rank[(k, wid)] = order
        else:
            unconfirmed_ids[k].add(wid)
            if str(r.get("error") or "") in (P.TIMEOUT, P.QUORUM_NOT_MET):
                timed_out_ids[k].add(wid)

    # Count measured PUT outcomes.
    measured_puts = [r for r in all_rows if r["phase"] == phase and r["op"] == "PUT"]
    timed_out_writes = sum(
        1
        for r in measured_puts
        if int(r["ok"]) == 0 and str(r.get("error") or "") in (P.TIMEOUT, P.QUORUM_NOT_MET)
    )
    failed_writes = sum(1 for r in measured_puts if int(r["ok"]) == 0)

    # Evaluate measured GETs that succeeded.
    measured_gets = [
        r for r in all_rows if r["phase"] == phase and r["op"] == "GET" and int(r["ok"]) == 1
    ]

    reads_evaluated = 0
    fresh_reads = 0
    stale_reads = 0
    reads_of_timed_out_writes = 0
    sibling_reads = 0

    for r in measured_gets:
        k = str(r["key"])
        raw_ids = str(r.get("write_ids") or "")
        returned = [w for w in raw_ids.split("|") if w]
        if not returned:
            continue

        if len(returned) > 1 or int(r.get("num_versions") or 1) > 1:
            sibling_reads += 1

        # Separate reads that observed an unconfirmed / timed-out write.
        if any(w in unconfirmed_ids[k] for w in returned):
            reads_of_timed_out_writes += 1
            continue

        g_start = float(r["start_ms"])
        # Find the latest confirmed write that completed at or before g_start.
        history = confirmed_by_key.get(k, [])
        latest_before = None
        for cw in history:
            if cw.end_ms <= g_start:
                if latest_before is None or cw.seq_order > latest_before.seq_order:
                    latest_before = cw

        if latest_before is None:
            continue

        reads_evaluated += 1
        returned_ranks = [confirmed_rank[(k, w)] for w in returned if (k, w) in confirmed_rank]
        if not returned_ranks:
            continue

        if max(returned_ranks) < latest_before.seq_order:
            stale_reads += 1
        else:
            fresh_reads += 1

    stale_read_rate = (stale_reads / reads_evaluated) if reads_evaluated > 0 else 0.0

    return {
        "reads_evaluated": reads_evaluated,
        "fresh_reads": fresh_reads,
        "stale_reads": stale_reads,
        "stale_read_rate": round(stale_read_rate, 6),
        "sibling_reads": sibling_reads,
        "timed_out_writes": timed_out_writes,
        "failed_writes": failed_writes,
        "reads_of_timed_out_writes": reads_of_timed_out_writes,
    }


def analyze_csv(csv_path: str | Path, *, phase: str = "measure", assumed_loaded: bool = True) -> dict[str, Any]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return analyze_staleness(rows, phase=phase, assumed_loaded=assumed_loaded)
