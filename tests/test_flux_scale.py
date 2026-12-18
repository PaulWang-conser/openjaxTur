"""Automatic flux_scale computation from the mesh / sidecar global size."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from openjaxTur import main, multiblock, runtime_config, solver
from openjaxTur.errors import SetupError


def test_scales_from_sizes():
    assert solver.scales_from_sizes((593, 121, 121)) == (14400, 71040, 71040)
    assert solver.scales_from_sizes((100, 40, 40)) == (1521, 3861, 3861)


def test_single_zone_uses_its_own_vertex_size(tmp_path):
    mesh = tmp_path / "single.cgns"
    mesh.write_bytes(b"")
    zone = SimpleNamespace(name="Zone1", vertex_size=(100, 40, 40))
    assert multiblock._flux_scale(str(mesh), (zone,)) == (1521.0, 3861.0, 3861.0)


def test_single_zone_selected_from_multizone_uses_its_size(tmp_path):
    mesh = tmp_path / "single_selected.cgns"
    mesh.write_bytes(b"")
    zone = SimpleNamespace(name="Zone2", vertex_size=(149, 121, 121))
    assert multiblock._flux_scale(str(mesh), (zone,)) == (14400.0, 17760.0, 17760.0)


def test_multizone_reads_sidecar_global_vertices():
    root = Path(__file__).resolve().parents[1]
    mesh = root / "case" / "les-dsm-df-hybrid" / "plate_df_4blk.cgns"
    sizes = [(148, 121, 121), (149, 121, 121), (149, 121, 121), (150, 121, 121)]
    zones = tuple(SimpleNamespace(name=f"Zone{i + 1}", vertex_size=size)
                  for i, size in enumerate(sizes))
    assert multiblock._flux_scale(str(mesh), zones) == (14400.0, 71040.0, 71040.0)


def test_multizone_without_global_vertices_raises(tmp_path):
    mesh = tmp_path / "split.cgns"
    mesh.write_bytes(b"")
    zones = (SimpleNamespace(name="A", vertex_size=(20, 10, 10)),
             SimpleNamespace(name="B", vertex_size=(20, 10, 10)))
    with pytest.raises(SetupError, match="global_vertices"):
        multiblock._flux_scale(str(mesh), zones)


def test_flux_scale_is_not_a_config_or_cli_option():
    assert "flux_scale" not in runtime_config._SCHEMA["numerics"]
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--flux-scale", "14400", "71040", "71040"])
