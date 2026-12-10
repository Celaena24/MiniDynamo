"""Start, stop, and kill MiniDynamo node processes.

Programmatic use (tests, load generator, failure controller):

    async with Cluster("configs/cluster5.json") as cluster:
        cluster.kill("n3")
        ...

CLI (runs in the foreground until Ctrl-C):

    python -m minidynamo.cluster --config configs/cluster5.json [--log-dir logs]
    python -m minidynamo.cluster --config configs/cluster5.json --nrw 3,1,3 --vnodes 128
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any, Iterable

from .client import Client
from .config import ClusterConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ClusterError(RuntimeError):
    pass


class Cluster:
    def __init__(
        self,
        config_path: str | Path,
        log_dir: str | Path | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """``overrides`` replaces config fields (e.g. {"R": 1, "W": 3}) for every node."""
        self.config_path = Path(config_path).resolve()
        self.config = ClusterConfig.from_file(self.config_path)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if overrides:
            # Nodes read their config from a file, so write the merged config out.
            self.config = self.config.with_overrides(**overrides)
            self._tmpdir = tempfile.TemporaryDirectory(prefix="minidynamo-")
            self.config_path = Path(self._tmpdir.name) / "cluster.json"
            self.config.to_file(self.config_path)
        self.log_dir = Path(log_dir) if log_dir else None
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self._logs: dict[str, IO[bytes]] = {}
        self._started: set[str] = set()

    async def __aenter__(self) -> "Cluster":
        try:
            await self.start()
        except BaseException:
            self.stop_all()
            raise
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.stop_all()

    # ----------------------------------------------------------------- control

    def start_node(self, node_id: str) -> None:
        self.config.node(node_id)  # validate id
        if self.is_alive(node_id):
            raise ClusterError(f"{node_id} is already running")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT), env.get("PYTHONPATH")]))
        out: IO[bytes] | None = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            out = open(self.log_dir / f"{node_id}.log", "ab")
            self._logs[node_id] = out
        cmd = [sys.executable, "-m", "minidynamo.node", "--id", node_id, "--config", str(self.config_path)]
        if node_id in self._started:
            cmd.append("--recovering")
        self._started.add(node_id)
        self.procs[node_id] = subprocess.Popen(
            cmd,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT if out else None,
        )

    async def start(self, ready_timeout: float = 10.0) -> None:
        for node_id in self.config.node_ids:
            self.start_node(node_id)
        await self.wait_ready(self.config.node_ids, ready_timeout)

    async def wait_ready(self, node_ids: list[str], timeout: float = 10.0) -> None:
        """Wait until every listed node answers PING."""
        deadline = time.monotonic() + timeout
        pending = set(node_ids)
        while pending:
            for node_id in list(pending):
                proc = self.procs.get(node_id)
                if proc is None or proc.poll() is not None:
                    code = None if proc is None else proc.returncode
                    raise ClusterError(f"{node_id} exited before becoming ready (code {code})")
                async with Client.for_node(self.config, node_id, timeout=0.5) as c:
                    if (await c.ping()).get("ok"):
                        pending.discard(node_id)
            if pending:
                if time.monotonic() > deadline:
                    raise ClusterError(f"nodes not ready after {timeout}s: {sorted(pending)}")
                await asyncio.sleep(0.05)

    def kill(self, node_id: str) -> None:
        """Crash a node immediately (SIGKILL), simulating a failure."""
        self._signal(node_id, kill=True)

    def stop(self, node_id: str, timeout: float = 5.0) -> None:
        """Shut a node down gracefully (SIGTERM), falling back to SIGKILL."""
        self._signal(node_id, kill=False, timeout=timeout)

    def stop_all(self, timeout: float = 5.0) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + timeout
        for proc in self.procs.values():
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for f in self._logs.values():
            f.close()
        self._logs.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def is_alive(self, node_id: str) -> bool:
        proc = self.procs.get(node_id)
        return proc is not None and proc.poll() is None

    def _signal(self, node_id: str, kill: bool, timeout: float = 5.0) -> None:
        proc = self.procs.get(node_id)
        if proc is None or proc.poll() is not None:
            return
        if kill:
            proc.kill()
        else:
            proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # ------------------------------------------------------- failure injection

    async def set_delay(self, src: str, dst: str, delay_ms: float) -> None:
        """Set outgoing RPC delay (in milliseconds) from ``src`` to ``dst``."""
        self.config.node(src)
        self.config.node(dst)
        if not self.is_alive(src):
            return
        async with Client.for_node(self.config, src) as c:
            resp = await c.fault(delays={dst: delay_ms / 1000.0})
            if not resp.get("ok"):
                raise ClusterError(f"failed to set delay on {src}: {resp}")

    async def delay_node(self, node_id: str, delay_ms: float) -> None:
        """Inject bidirectional RPC delay (in ms) between ``node_id`` and all peers."""
        self.config.node(node_id)
        others = [n for n in self.config.node_ids if n != node_id]
        delay_s = delay_ms / 1000.0
        if self.is_alive(node_id):
            async with Client.for_node(self.config, node_id) as c:
                resp = await c.fault(delays={peer: delay_s for peer in others})
                if not resp.get("ok"):
                    raise ClusterError(f"failed to set delays on {node_id}: {resp}")
        for peer in others:
            if self.is_alive(peer):
                async with Client.for_node(self.config, peer) as c:
                    resp = await c.fault(delays={node_id: delay_s})
                    if not resp.get("ok"):
                        raise ClusterError(f"failed to set delay on {peer}: {resp}")

    async def partition(self, group_a: Iterable[str], group_b: Iterable[str]) -> None:
        """Create a bidirectional network partition between ``group_a`` and ``group_b``."""
        a = [str(x) for x in group_a]
        b = [str(x) for x in group_b]
        for nid in a + b:
            self.config.node(nid)
        if set(a) & set(b):
            raise ValueError("partition groups must be disjoint")
        for nid in a:
            if self.is_alive(nid):
                async with Client.for_node(self.config, nid) as c:
                    resp = await c.fault(block=b)
                    if not resp.get("ok"):
                        raise ClusterError(f"failed to block {b} on {nid}: {resp}")
        for nid in b:
            if self.is_alive(nid):
                async with Client.for_node(self.config, nid) as c:
                    resp = await c.fault(block=a)
                    if not resp.get("ok"):
                        raise ClusterError(f"failed to block {a} on {nid}: {resp}")

    async def heal(self) -> None:
        """Clear all injected RPC delays and network partitions on all alive nodes."""
        for nid in self.config.node_ids:
            if self.is_alive(nid):
                async with Client.for_node(self.config, nid) as c:
                    resp = await c.fault(clear=True)
                    if not resp.get("ok"):
                        raise ClusterError(f"failed to clear faults on {nid}: {resp}")

    async def save_snapshot(self) -> None:
        """Save an in-memory snapshot of storage and vector clocks on all alive nodes."""
        for nid in self.config.node_ids:
            if self.is_alive(nid):
                async with Client.for_node(self.config, nid) as c:
                    await c.fault(snapshot_save=True)

    async def restore_snapshot(self) -> None:
        """Restore storage and vector clocks from the last saved snapshot on all alive nodes."""
        for nid in self.config.node_ids:
            if self.is_alive(nid):
                async with Client.for_node(self.config, nid) as c:
                    await c.fault(snapshot_restore=True)


async def _amain(args: argparse.Namespace) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    overrides: dict[str, Any] = {}
    if args.nrw:
        try:
            overrides["N"], overrides["R"], overrides["W"] = (int(x) for x in args.nrw.split(","))
        except ValueError:
            raise SystemExit("--nrw must look like 3,2,2") from None
    if args.vnodes:
        overrides["vnodes"] = args.vnodes
    async with Cluster(args.config, log_dir=args.log_dir, overrides=overrides) as cluster:
        cfg = cluster.config
        nodes = ", ".join(f"{n.id}@{n.host}:{n.port}" for n in cfg.nodes)
        print(f"cluster ready (N={cfg.N}, R={cfg.R}, W={cfg.W}, vnodes={cfg.vnodes}): {nodes}  (Ctrl-C to stop)", flush=True)
        await stop.wait()
    print("cluster stopped", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local MiniDynamo cluster")
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-dir", default=None, help="write each node's output to <dir>/<id>.log")
    parser.add_argument("--nrw", default=None, help="override N,R,W, e.g. 3,1,3")
    parser.add_argument("--vnodes", type=int, default=None, help="override virtual nodes per node")
    asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    main()
