"""Tests for vector clocks, sibling detection, and conflict resolution."""

from __future__ import annotations

import pytest
from conftest import make_config

from minidynamo.client import Client
from minidynamo.node import Node
from minidynamo.storage import (
    Storage,
    Versioned,
    prune_versions,
    vc_compare,
    vc_dominates,
    vc_from_context,
    vc_increment,
    vc_merge,
    vc_normalize,
)


def test_vc_compare_and_dominates():
    assert vc_compare({}, {}) == "equal"
    assert vc_compare({"n1": 1}, {"n1": 1}) == "equal"
    assert vc_compare({"n1": 2}, {"n1": 1}) == "after"
    assert vc_compare({"n1": 1}, {"n1": 2}) == "before"
    assert vc_compare({"n1": 1, "n2": 1}, {"n1": 1}) == "after"
    assert vc_compare({"n1": 2, "n2": 1}, {"n1": 1, "n2": 2}) == "concurrent"
    assert vc_dominates({"n1": 2, "n2": 1}, {"n1": 1, "n2": 1})
    assert not vc_dominates({"n1": 2}, {"n2": 1})


def test_vc_merge_and_increment():
    merged = vc_merge([{"n1": 2, "n2": 1}, {"n1": 1, "n2": 3, "n3": 1}])
    assert merged == {"n1": 2, "n2": 3, "n3": 1}
    inc = vc_increment(merged, "n2")
    assert inc == {"n1": 2, "n2": 4, "n3": 1}
    assert merged["n2"] == 3  # original not mutated


def test_vc_from_context_formats():
    assert vc_from_context(None) == {}
    assert vc_from_context({"n1": 2}) == {"n1": 2}
    assert vc_from_context({"value": "x", "version": {"n1": 3}}) == {"n1": 3}
    assert vc_from_context([{"n1": 2}, {"n2": 4}]) == {"n1": 2, "n2": 4}
    assert vc_from_context(
        [{"value": "a", "version": {"n1": 2}}, {"value": "b", "version": {"n2": 1}}]
    ) == {"n1": 2, "n2": 1}
    with pytest.raises(ValueError):
        vc_from_context("invalid")


def test_storage_retains_siblings_and_prunes_ancestors():
    s = Storage()
    v0 = Versioned("v0", {"n1": 1})
    v_a = Versioned("v_a", {"n1": 2})
    v_b = Versioned("v_b", {"n1": 1, "n2": 1})
    v_resolved = Versioned("v_merged", {"n1": 2, "n2": 1, "n3": 1})

    s.put("k", v0)
    assert s.get("k") == [v0]

    # v_a dominates v0 -> replaces v0
    s.put("k", v_a)
    assert s.get("k") == [v_a]

    # v_b is concurrent with v_a -> both stored as siblings
    s.put("k", v_b)
    assert sorted(v.value for v in s.get("k")) == ["v_a", "v_b"]

    # Putting an already-dominated version v0 is ignored
    s.put("k", v0)
    assert sorted(v.value for v in s.get("k")) == ["v_a", "v_b"]

    # v_resolved dominates both v_a and v_b -> collapses siblings to one version
    s.put("k", v_resolved)
    assert s.get("k") == [v_resolved]


def test_prune_versions_deduplicates_identical_clocks():
    v1 = Versioned("first", {"n1": 1})
    v2 = Versioned("second", {"n1": 1})
    assert prune_versions([v1, v2]) == [v2]


def test_vc_normalize_validates_counters_and_drops_zeros():
    assert vc_normalize({"n1": 0, "n2": 3}) == {"n2": 3}
    assert vc_normalize({"node": "n1", "counter": 2}) == {"n1": 2}
    assert vc_compare({}, {"n1": 0}) == "equal"
    for bad in ({"n1": True}, {"n1": -1}, {"n1": 1.5}, {"": 1}, [("n1", 1)]):
        with pytest.raises(ValueError):
            vc_normalize(bad)


def test_prune_versions_keeps_three_way_siblings_and_drops_their_ancestor():
    base = Versioned("base", {"n1": 1})
    a = Versioned("a", {"n1": 2})
    b = Versioned("b", {"n1": 1, "n2": 1})
    c = Versioned("c", {"n1": 1, "n3": 1})
    assert sorted(v.value for v in prune_versions([base, a, b, c])) == ["a", "b", "c"]


def test_vc_from_context_rejects_bad_shapes():
    for bad in (5, "n1", [1, 2], [{"n1": 1}, "x"], {"n1": -2}):
        with pytest.raises(ValueError):
            vc_from_context(bad)


async def test_cluster_sibling_detection_and_merged_context_resolution():
    cfg = make_config(5, N=3, R=2, W=2)
    nodes = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in nodes.values():
        await n.start()
    try:
        key = "cart:42"
        # 1. Initial write on n1 creates base version {"n1": 1}
        async with Client.for_node(cfg, "n1") as c1:
            r0 = await c1.put(key, "milk")
            assert r0["ok"]
            base_ctx = r0["version"]

        # 2. Two clients concurrently update from the same base context via different coordinators
        async with Client.for_node(cfg, "n1") as c1, Client.for_node(cfg, "n2") as c2:
            w1 = await c1.put(key, "milk,eggs", context=base_ctx)
            w2 = await c2.put(key, "milk,bread", context=base_ctx)
            assert w1["ok"] and w2["ok"]
            assert vc_compare(w1["version"], w2["version"]) == "concurrent"

        # 3. Reading the key returns both siblings and their merged context
        async with Client.for_node(cfg, "n3") as c3:
            read_sibs = await c3.get(key)
            assert read_sibs["ok"]
            assert sorted(v["value"] for v in read_sibs["values"]) == ["milk,bread", "milk,eggs"]
            merged_ctx = read_sibs["context"]
            assert merged_ctx == vc_merge([w1["version"], w2["version"]])

            # 4. Client resolves conflict by writing merged value with merged context
            resolved = await c3.put(key, "milk,eggs,bread", context=merged_ctx)
            assert resolved["ok"]
            assert vc_dominates(resolved["version"], w1["version"])
            assert vc_dominates(resolved["version"], w2["version"])

            # 5. Subsequent read sees a single resolved version
            after = await c3.get(key)
            assert after["ok"]
            assert [v["value"] for v in after["values"]] == ["milk,eggs,bread"]
    finally:
        for n in nodes.values():
            await n.stop()
