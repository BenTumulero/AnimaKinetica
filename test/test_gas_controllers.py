"""Cascade-boundary kLa values against direct evaluation of the correlation."""

import pytest

from animakinetica import GasController, SimulationParameters
from animakinetica.models.gas_controllers import create_gas_controller_model


@pytest.mark.parametrize("volume_factor", [0.01, 0.5, 1.0, 3.0, 100.0])
def test_kla_boundaries_match_correlation(volume_factor):
    params = SimulationParameters.load_parameters([
        "base_parameters",
        "stoichiometry/anab_GFI",
        "stoichiometry/cata_GFI",
        "cell_properties/cell_GFI",
    ])
    model = create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params)
    volume = model.V_current * volume_factor
    model.control_DO(V=volume, D=0.0, C_O2_in=0.0, C_O2=0.0, q_O2=0.0, Xv=0.0)

    assert model.V_current == volume
    for actual, N, Fg in [
        (model.klO2a_at_min_N_min_Fg, model.N_min, model.Fg_min),
        (model.klO2a_at_max_N_min_Fg, model.N_max, model.Fg_min),
        (model.klO2a_at_min_N_max_Fg, model.N_min, model.Fg_max),
        (model.klO2a_at_max_N_max_Fg, model.N_max, model.Fg_max),
    ]:
        expected = model._calculate_klO2a_from_correlation(N, Fg)
        assert actual == pytest.approx(expected, rel=1e-12)
