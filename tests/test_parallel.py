"""Block-to-device assignment, ``parallel`` / ``kstep_check`` config, and multi-device parity."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from openjaxTur import device_assign, main, runtime_config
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


def _config(tmp_path, parallel=None, output=None):
    mesh = tmp_path / "mesh.cgns"
    mesh.write_bytes(b"")
    raw = {"mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"wall_temperature": 1.0}}
    if parallel is not None:
        raw["parallel"] = parallel
    if output is not None:
        raw["output"] = output
    return runtime_config.config_from_dict(raw).values


def test_config_parses_parallel_and_kstep_check(tmp_path):
    values = _config(tmp_path, {"gpus": [0, 1], "assign": {"Zone1": 0, "Zone2": 1}},
                     output={"kstep_check": 10})
    assert values["parallel_gpus"] == (0, 1)
    assert values["parallel_assign"] == {"Zone1": 0, "Zone2": 1}
    assert values["kstep_check"] == 10
    values = _config(tmp_path, {"assign": "auto"})
    assert values["parallel_assign"] == "auto"
    values = _config(tmp_path, {"assign": [0, 0, 1, 1]})
    assert values["parallel_assign"] == (0, 0, 1, 1)
    defaults = main.build_parser().parse_args([])
    assert defaults.kstep_check == 1


def test_config_rejects_bad_parallel_or_kstep_check(tmp_path):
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
    with pytest.raises(runtime_config.ConfigError, match="kstep_check"):
        _config(tmp_path, output={"kstep_check": 0})


def test_multidevice_bitwise_parity_and_nonzero_device_isolation(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    mesh_script = repo_root / "case" / "les-dsm-df-hybrid" / "make_plate_df_cgns.py"
    mesh_path = tmp_path / "small_4blk.cgns"
    subprocess.run(
        [sys.executable, str(mesh_script),
         "--ramp", "0.3", "--ramp-n", "20",
         "--study", "0.2", "--study-n", "10",
         "--buffer-n", "6", "--ny", "15", "--nz", "15",
         "--blocks", "4", "--out", str(mesh_path)],
        check=True, capture_output=True, text=True,
    )

    driver = tmp_path / "run_multidev_check.py"
    driver.write_text(textwrap.dedent("""
        import gc
        import sys
        from pathlib import Path
        import h5py
        import jax
        import numpy as np
        from openjaxTur import io, library as oj, runner

        assert len(jax.local_devices()) == 4
        cpu0 = jax.local_devices()[0]
        tmp = Path(sys.argv[1])
        mesh_path = tmp / "small_4blk.cgns"

        with h5py.File(mesh_path, "r") as f:
            y_arr = f["Base/Zone1/GridCoordinates/CoordinateY/ data"][:]
        y_1d = np.asarray(y_arr[0, :, 0], dtype=np.float64)
        ny = len(y_1d)

        inlet_path = tmp / "inlet.dat"
        with open(inlet_path, "w", encoding="utf-8") as fh:
            fh.write("y rho u v T\\n")
            for j, yv in enumerate(y_1d):
                u = 0.0 if j == 0 else min(1.0, float(yv / y_1d[-1]) ** 0.3)
                fh.write(f"{yv:.16e} 1.0 {u:.16e} 0.0 1.0\\n")

        target_path = tmp / "target.dat"
        with open(target_path, "w", encoding="utf-8") as fh:
            fh.write("y uu uv uw vv vw ww Lx Ly Lz\\n")
            for j, yv in enumerate(y_1d):
                amp = 0.0 if j == 0 else 1e-4
                fh.write(f"{yv:.16e} {amp} 0.0 0.0 {amp} 0.0 {amp} 0.02 0.01 0.01\\n")

        def make_cfg(out_dir, parallel, *, kstep_check=1, restart=None, end_time=3e-5):
            cfg = {
                "case": {"name": "external_flow"},
                "mesh": {"format": "cgns", "file": str(mesh_path)},
                "boundary": {
                    "wall_temperature": 1.9, "aoa": 0.0, "aoss": 0.0,
                    "inflow": "digital_filter", "inflow_profile": str(inlet_path),
                },
                "digitalfilter": {
                    "target": str(target_path), "seed": 42, "temperature": 1.0, "u0": 1.0,
                },
                "physics": {
                    "Re": 635000.0, "Ama": 2.25, "ref_t": 169.44,
                    "pr": 0.7, "prt": 0.9, "turbulence": "les-dsm",
                },
                "numerics": {
                    "scheme": "hybrid-up7w7w5JAM", "viscous": True,
                    "vis_order": "CD6", "precision_plan": "two-float",
                    "compile_cache": True,
                    "compile_cache_dir": str(tmp / "jax-cache"),
                },
                "time": {"dt": 1e-5, "end_time": end_time},
                "output": {
                    "dir": str(out_dir), "kstep_show": 3,
                    "kstep_save": 3, "kstep_check": kstep_check,
                },
                "statistics": {"istride": 1, "time_mean": 0.0},
            }
            if parallel is not None:
                cfg["parallel"] = parallel
            if restart is not None:
                cfg["time"]["restart"] = str(restart)
            return cfg

        def live_cpu0_arrays():
            gc.collect()
            out = []
            for obj in gc.get_objects():
                if isinstance(obj, jax.Array) and not obj.is_deleted():
                    if cpu0 in obj.devices():
                        out.append((obj.shape, str(obj.dtype)))
            return out

        # 1. Run non-zero device layouts FIRST before cpu:0 is ever used!
        for tag, parallel, kcheck in (
            ("dev_1", {"gpus": [1]}, 1),
            ("dev_1_2", {"gpus": [1, 2]}, 1),
            ("dev_1_2_alt", {"gpus": [1, 2], "assign": [1, 2, 1, 2]}, 3),
        ):
            out_dir = tmp / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            case = oj.load(make_cfg(out_dir, parallel, kstep_check=kcheck))
            started = runner.start(case)
            for _ in runner.advance(started):
                pass
            leaked = live_cpu0_arrays()
            assert leaked == [], f"{tag} leaked arrays onto cpu:0: {leaked}"

        # Also test restart on non-zero devices [1, 2] without touching cpu:0
        rst_dir = tmp / "dev_1_2_rst"
        rst_dir.mkdir(parents=True, exist_ok=True)
        ckpt_step3 = tmp / "dev_1_2" / "small_4blk-istep-00000003.npz"
        rst_case = oj.load(make_cfg(
            rst_dir, {"gpus": [1, 2]}, restart=ckpt_step3, end_time=4e-5))
        rst_started = runner.start(rst_case)
        for _ in runner.advance(rst_started):
            pass
        assert live_cpu0_arrays() == []

        # 2. Run default [0], 2-dev [0, 1], and 4-dev [0, 1, 2, 3] and verify bitwise equality
        for tag, parallel in (
            ("dev_0", {"gpus": [0]}),
            ("dev_0_1", {"gpus": [0, 1]}),
            ("dev_0_1_2_3", {"gpus": [0, 1, 2, 3]}),
        ):
            out_dir = tmp / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            oj.run(oj.load(make_cfg(out_dir, parallel)))

        ref_npz, _ = io.load_npz(tmp / "dev_0" / "small_4blk-istep-00000003.npz")
        for tag in ("dev_1", "dev_0_1", "dev_1_2", "dev_1_2_alt", "dev_0_1_2_3"):
            got_npz, _ = io.load_npz(tmp / tag / "small_4blk-istep-00000003.npz")
            for key in [f"b{i}" for i in range(4)] + [
                f"_lo{i}" for i in range(4)
            ] + [f"_mean{i}" for i in range(4)] + [f"_mu_t{i}" for i in range(4)]:
                assert key in ref_npz and key in got_npz, f"missing {key} in {tag}"
                assert np.array_equal(ref_npz[key], got_npz[key]), (
                    f"{tag} {key} max diff = {np.max(np.abs(ref_npz[key] - got_npz[key]))}"
                )
    """), encoding="utf-8")

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    existing_pp = env.get("PYTHONPATH", "")
    src_dir = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    subprocess.run([sys.executable, str(driver), str(tmp_path)], check=True, env=env)
