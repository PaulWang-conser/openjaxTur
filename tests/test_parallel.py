"""Block-to-device assignment and the ``parallel`` config group."""

import pytest

from openjaxTur import device_assign, runtime_config
from openjaxTur.errors import SetupError

NAMES = ["Zone1", "Zone2", "Zone3", "Zone4"]
SIZES = [(149, 121, 121), (149, 121, 121), (149, 121, 121), (150, 121, 121)]
CHAIN = [("Zone1", "Zone2", 14400, "cut"), ("Zone2", "Zone3", 14400, "cut"),
         ("Zone3", "Zone4", 14400, "cut")]


def test_chain_two_gpus_keeps_neighbours_together():
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, CHAIN, 2)
    assert chosen == [0, 0, 1, 1]
    assert info["mode"] == "auto"
    assert info["cut_interfaces"] == 1


def test_four_gpus_one_block_each():
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4)
    assert chosen == [0, 1, 2, 3]
    assert info["cut_interfaces"] == 3


def test_three_gpus_uses_every_device_with_two_cuts():
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, CHAIN, 3)
    assert sorted(set(chosen)) == [0, 1, 2]
    assert info["cut_interfaces"] == 2


def test_fewer_blocks_than_gpus_uses_first_devices():
    chosen, info = device_assign.assign_blocks(NAMES[:2], SIZES[:2], [], 4)
    assert chosen == [0, 1]
    assert set(info["totals"]) == {0, 1}


def test_star_balances_two_and_two():
    edges = [("Zone1", "Zone2", 100, "cut"), ("Zone1", "Zone3", 100, "cut"),
             ("Zone1", "Zone4", 100, "cut")]
    chosen, _info = device_assign.assign_blocks(NAMES, SIZES, edges, 2)
    assert sorted([chosen.count(0), chosen.count(1)]) == [2, 2]
    assert chosen.count(0) == 2


def test_disconnected_pairs_stay_on_separate_gpus():
    edges = [("Zone1", "Zone2", 100, "cut"), ("Zone3", "Zone4", 100, "cut")]
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, edges, 2)
    assert chosen == [0, 0, 1, 1]
    assert info["cut_interfaces"] == 0


def test_gpus_subset_and_reordering():
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4, gpus=[2, 0])
    assert chosen == [2, 2, 0, 0]
    assert info["usable"] == [2, 0]


def test_manual_list_and_dict():
    chosen, info = device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4, assign=[1, 0, 1, 0])
    assert chosen == [1, 0, 1, 0]
    assert info["mode"] == "manual"
    chosen, _info = device_assign.assign_blocks(
        NAMES, SIZES, CHAIN, 4,
        assign={"Zone1": 0, "Zone2": 1, "Zone3": 0, "Zone4": 1})
    assert chosen == [0, 1, 0, 1]


def test_manual_missing_or_unknown_block_rejected():
    with pytest.raises(SetupError, match="missing"):
        device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4,
                                    assign={"Zone1": 0, "Zone2": 0, "Zone3": 0})
    with pytest.raises(SetupError, match="unknown"):
        device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4,
                                    assign={"Zone1": 0, "Zone2": 0, "Zone3": 0, "Zone4": 0,
                                            "Zone5": 0})


def test_manual_index_must_be_in_gpus_and_visible():
    with pytest.raises(SetupError, match="not in parallel.gpus"):
        device_assign.assign_blocks(NAMES, SIZES, CHAIN, 2, gpus=[0], assign=[0, 1, 0, 1])
    with pytest.raises(SetupError, match="visible"):
        device_assign.assign_blocks(NAMES, SIZES, CHAIN, 2, gpus=[2])
    with pytest.raises(SetupError, match=r"block\(s\)"):
        device_assign.assign_blocks(NAMES, SIZES, CHAIN, 4, assign=[0, 1])


def _config(tmp_path, parallel):
    mesh = tmp_path / "mesh.cgns"
    mesh.write_bytes(b"")
    raw = {"mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"wall_temperature": 1.0}}
    if parallel is not None:
        raw["parallel"] = parallel
    return runtime_config.config_from_dict(raw).values


def test_config_parses_parallel_group(tmp_path):
    values = _config(tmp_path, {"gpus": [0, 1], "assign": {"Zone1": 0, "Zone2": 1}})
    assert values["parallel_gpus"] == (0, 1)
    assert values["parallel_assign"] == {"Zone1": 0, "Zone2": 1}
    values = _config(tmp_path, {"assign": "auto"})
    assert values["parallel_assign"] == "auto"
    values = _config(tmp_path, {"assign": [0, 0, 1, 1]})
    assert values["parallel_assign"] == (0, 0, 1, 1)


def test_config_rejects_bad_parallel_values(tmp_path):
    with pytest.raises(runtime_config.ConfigError, match="more than once"):
        _config(tmp_path, {"gpus": [0, 0]})
    with pytest.raises(runtime_config.ConfigError, match="non-negative integer"):
        _config(tmp_path, {"gpus": [-1]})
    with pytest.raises(runtime_config.ConfigError, match="needs \"auto\""):
        _config(tmp_path, {"assign": "fast"})
    with pytest.raises(runtime_config.ConfigError, match="not in parallel.gpus"):
        _config(tmp_path, {"gpus": [0], "assign": [0, 1, 0, 1]})
    with pytest.raises(runtime_config.ConfigError, match="unknown fields"):
        _config(tmp_path, {"device": 0})
