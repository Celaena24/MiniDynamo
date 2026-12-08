"""Tests for reassignment and virtual-node load balance experiment modules."""

from __future__ import annotations

from experiments.plot_results import plot_reassignment, plot_vnode_balance
from experiments.reassignment import evaluate_reassignment, save_reassignment
from experiments.vnode_balance import evaluate_vnode_balance, save_vnode_balance


def test_reassignment_consistent_vs_modulo(tmp_path):
    rows = evaluate_reassignment(num_keys=2000, vnode_counts=(1, 16, 64))
    by_scheme = {r["scheme"]: r for r in rows}

    # Modulo hashing moves ~5/6 (83.3%) of keys
    assert 0.78 < by_scheme["hash_mod_n"]["primary_fraction_moved"] < 0.88
    assert not by_scheme["hash_mod_n"]["only_moves_to_n6"]

    # Consistent hashing with 64 vnodes moves ~1/6 (16.7%) of keys, and ONLY to n6
    ch64 = by_scheme["consistent_hashing_v64"]
    assert 0.10 < ch64["primary_fraction_moved"] < 0.25
    assert ch64["only_moves_to_n6"] is True

    csv_p, json_p = save_reassignment(rows, tmp_path)
    assert csv_p.exists() and json_p.exists()
    plot_p = plot_reassignment(tmp_path, tmp_path)
    assert plot_p is not None and plot_p.exists()


def test_vnode_balance_1_16_64(tmp_path):
    data = evaluate_vnode_balance(vnode_counts=(1, 16, 64), num_keys=2000, num_samples=10_000, seeds=(1, 2))
    summaries = {r["vnodes"]: r for r in data["summary"]}
    assert set(summaries) == {1, 16, 64}
    # Higher vnode counts reduce key-ownership and ring-share standard deviation
    assert summaries[64]["ring_share_stdev"] < summaries[16]["ring_share_stdev"] < summaries[1]["ring_share_stdev"]
    assert summaries[64]["primary_key_cv"] < summaries[1]["primary_key_cv"]

    csv_p, json_p = save_vnode_balance(data, tmp_path)
    assert csv_p.exists() and json_p.exists()
    plot_p = plot_vnode_balance(tmp_path, tmp_path)
    assert plot_p is not None and plot_p.exists()
