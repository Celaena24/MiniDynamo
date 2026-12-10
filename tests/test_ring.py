import statistics

import pytest

from minidynamo.ring import RING_SIZE, Ring, hash_key

NODES = ["n1", "n2", "n3", "n4", "n5"]
KEYS = [f"user{i}" for i in range(10_000)]


def test_hash_is_stable_64bit():
    # Fixed value guards against accidental changes to the hash function,
    # which would silently change placement across runs.
    assert hash_key("user0") == 4418453339200256908
    assert 0 <= hash_key("anything") < RING_SIZE


def test_deterministic_across_instances():
    a, b = Ring(NODES, 64), Ring(list(reversed(NODES)), 64)
    assert all(a.preference_list(k, 3) == b.preference_list(k, 3) for k in KEYS[:2000])


def test_lookup_is_first_in_preference_list():
    ring = Ring(NODES, 64)
    for k in KEYS[:2000]:
        assert ring.lookup(k) == ring.preference_list(k, 3)[0]


@pytest.mark.parametrize("vnodes", [1, 8, 64])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_preference_list_distinct_physical_nodes(vnodes, n):
    ring = Ring(NODES, vnodes)
    for k in KEYS[:2000]:
        pref = ring.preference_list(k, n)
        assert len(pref) == n
        assert len(set(pref)) == n
        assert set(pref) <= set(NODES)


def test_preference_list_bounds():
    ring = Ring(NODES, 8)
    with pytest.raises(ValueError):
        ring.preference_list("k", 6)
    with pytest.raises(ValueError):
        ring.preference_list("k", 0)
    with pytest.raises(LookupError):
        Ring([], 8).lookup("k")


def test_wraparound():
    ring = Ring(NODES, 4)
    first_owner = ring._owners[0]
    # A hash past the last token wraps to the first token.
    assert ring.preference_list_for_hash(RING_SIZE - 1, 1) == [first_owner]
    assert ring.preference_list_for_hash(ring._tokens[-1] + 1, 1) == [first_owner]
    # A hash exactly on a token belongs to that token's node.
    assert ring.preference_list_for_hash(ring._tokens[3], 1) == [ring._owners[3]]


def test_preference_list_walks_clockwise():
    ring = Ring(NODES, 4)
    h = ring._tokens[0]
    expected = []
    for owner in ring._owners:
        if owner not in expected:
            expected.append(owner)
    assert ring.preference_list_for_hash(h, 5) == expected


def test_adding_node_only_moves_keys_to_new_node():
    before = Ring(NODES, 64)
    after = Ring(NODES, 64)
    after.add_node("n6")
    moved = 0
    for k in KEYS:
        old, new = before.lookup(k), after.lookup(k)
        if old != new:
            assert new == "n6"
            moved += 1
    # Ideal is 1/6 of keys; allow slack for hashing variance.
    assert 0.10 < moved / len(KEYS) < 0.25


def test_adding_node_changes_replicas_only_by_including_it():
    before = Ring(NODES, 64)
    after = Ring(NODES, 64)
    after.add_node("n6")
    for k in KEYS[:3000]:
        old, new = before.preference_list(k, 3), after.preference_list(k, 3)
        if old != new:
            assert "n6" in new
            assert [x for x in new if x != "n6"] == old[: len([x for x in new if x != "n6"])]


def test_removing_node_only_moves_its_keys():
    full = Ring(NODES, 64)
    smaller = Ring(NODES, 64)
    smaller.remove_node("n3")
    for k in KEYS:
        if full.lookup(k) != "n3":
            assert smaller.lookup(k) == full.lookup(k)
        else:
            assert smaller.lookup(k) != "n3"


def test_remove_then_readd_restores_placement():
    original = Ring(NODES, 64)
    ring = Ring(NODES, 64)
    ring.remove_node("n2")
    ring.add_node("n2")
    assert all(ring.preference_list(k, 3) == original.preference_list(k, 3) for k in KEYS[:3000])


def test_each_node_places_exactly_vnodes_tokens():
    ring = Ring(NODES, 16)
    assert len(ring._tokens) == len(NODES) * 16
    assert all(ring._owners.count(n) == 16 for n in NODES)
    assert ring._tokens == sorted(ring._tokens)


def test_membership_errors():
    ring = Ring(NODES, 8)
    with pytest.raises(ValueError):
        ring.add_node("n1")
    with pytest.raises(ValueError):
        Ring(["a", "a"], 8)
    with pytest.raises(ValueError):
        Ring(NODES, 0)


def test_ownership_sums_to_one():
    for vnodes in (1, 16, 128):
        own = Ring(NODES, vnodes).ownership()
        assert set(own) == set(NODES)
        assert sum(own.values()) == pytest.approx(1.0)


def test_more_vnodes_balances_load():
    def spread(vnodes):
        return statistics.pstdev(Ring(NODES, vnodes).ownership().values())

    assert spread(256) < spread(16) < spread(1)
    # With 256 vnodes every node owns close to 1/5 of the ring.
    own = Ring(NODES, 256).ownership()
    assert all(0.15 < s < 0.25 for s in own.values())


def test_single_node_ring():
    ring = Ring(["solo"], 1)
    assert ring.preference_list("k", 1) == ["solo"]
    assert ring.ownership() == {"solo": pytest.approx(1.0)}
