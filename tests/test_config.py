from pathlib import Path

import pytest

from minidynamo.config import ClusterConfig, NodeInfo

ROOT = Path(__file__).resolve().parent.parent


def test_load_cluster5():
    cfg = ClusterConfig.from_file(ROOT / "configs" / "cluster5.json")
    assert cfg.node_ids == ["n1", "n2", "n3", "n4", "n5"]
    assert (cfg.N, cfg.R, cfg.W) == (3, 2, 2)
    assert cfg.node("n3").port == 7003
    assert cfg.rpc_timeout == 0.5


def test_file_roundtrip(tmp_path):
    cfg = ClusterConfig.from_file(ROOT / "configs" / "cluster5.json")
    cfg.to_file(tmp_path / "c.json")
    assert ClusterConfig.from_file(tmp_path / "c.json") == cfg


def test_overrides_revalidate():
    cfg = ClusterConfig.from_file(ROOT / "configs" / "cluster5.json")
    assert cfg.with_overrides(R=1, W=3).W == 3
    with pytest.raises(ValueError):
        cfg.with_overrides(R=4)


NODES = [NodeInfo("a", "127.0.0.1", 1), NodeInfo("b", "127.0.0.1", 2), NodeInfo("c", "127.0.0.1", 3)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nodes": NODES, "N": 4},
        {"nodes": NODES, "R": 0},
        {"nodes": NODES, "W": 4},
        {"nodes": NODES, "rpc_timeout_ms": 0},
        {"nodes": NODES[:2] + [NodeInfo("a", "127.0.0.1", 9)], "N": 2, "R": 1, "W": 1},
        {"nodes": NODES[:2] + [NodeInfo("c", "127.0.0.1", 1)], "N": 2, "R": 1, "W": 1},
    ],
)
def test_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        ClusterConfig(**kwargs)


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        ClusterConfig.from_dict({"nodes": [{"id": "a", "host": "h", "port": 1}], "N": 1, "R": 1, "W": 1, "typo": 1})
