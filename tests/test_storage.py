import pytest

from minidynamo.storage import Storage, Versioned


def test_get_missing_is_empty():
    assert Storage().get("nope") == []


def test_put_get_overwrite():
    s = Storage()
    s.put("k", Versioned("v1", {"node": "n1", "counter": 1}))
    s.put("k", Versioned("v2", {"node": "n1", "counter": 2}))
    assert [v.value for v in s.get("k")] == ["v2"]
    assert len(s) == 1 and "k" in s


def test_get_returns_copy():
    s = Storage()
    s.put("k", Versioned("v", {}))
    s.get("k").clear()
    assert len(s.get("k")) == 1


def test_versioned_from_dict_validation():
    assert Versioned.from_dict({"value": "a", "version": None}).version == {}
    with pytest.raises(ValueError):
        Versioned.from_dict({"value": 5})
    with pytest.raises(ValueError):
        Versioned.from_dict({"value": "a", "version": [1]})
