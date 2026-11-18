"""Start, stop, and kill MiniDynamo node processes.

Programmatic use (tests, load generator, failure controller):

    async with Cluster("configs/cluster5.json") as cluster:
        cluster.kill("n3")
        ...

CLI (runs in the foreground until Ctrl-C):

    python -m minidynamo.cluster --config configs/cluster5.json [--log-dir logs]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

from .client import Client
from .config import ClusterConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ClusterError(RuntimeError):
    pass


class Cluster:
    def __init__(self, config_path: str | Path, log_dir: str | Path | None = None) -> None:
        self.config_path = Path(config_path).resolve()
        self.config = ClusterConfig.from_file(self.config_path)
        self.log_dir = Path(log_dir) if log_dir else None
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self._logs: dict[str, IO[bytes]] = {}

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
        self.procs[node_id] = subprocess.Popen(
            [sys.executable, "-m", "minidynamo.node", "--id", node_id, "--config", str(self.config_path)],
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


async def _amain(args: argparse.Namespace) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    async with Cluster(args.config, log_dir=args.log_dir) as cluster:
        nodes = ", ".join(f"{n.id}@{n.host}:{n.port}" for n in cluster.config.nodes)
        print(f"cluster ready: {nodes}  (Ctrl-C to stop)", flush=True)
        await stop.wait()
    print("cluster stopped", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local MiniDynamo cluster")
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-dir", default=None, help="write each node's output to <dir>/<id>.log")
    asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    main()
