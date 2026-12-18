"""Smoke tests: package import, CLI parser and configuration validation."""

import pytest


def test_package_imports():
    from openjaxTur import (boundary, cases, config, fields, io, library, main,
                            multiblock, runner, runtime_config, schemes, solver,
                            turbulentModel, viscous)
    assert config.precision_name() == "float32"
    assert cases.CASE_NAMES == ("external_flow",)


def test_cli_parser_defaults():
    from openjaxTur import main
    ns = main.build_parser().parse_args(["--config", "input.json", "--dt", "1e-4"])
    assert ns.case == "external_flow"
    assert ns.dt == 1e-4


def test_config_requires_cgns_mesh():
    from openjaxTur import runtime_config
    with pytest.raises(runtime_config.ConfigError):
        runtime_config.config_from_dict({"case": {"name": "external_flow"}})
