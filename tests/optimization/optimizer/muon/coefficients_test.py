from typing import Literal, get_args

import pytest

from trainstation.optimization.optimizer import Muon
from trainstation.optimization.optimizer.muon import NS_COEFFICIENTS


def test_every_coefficient_type_has_its_newton_schulz_iterations() -> None:
    # the coefficient_type values of Muon's config and the sets of coefficients
    (literal, _) = get_args(Muon.Config.model_fields["coefficient_type"].annotation)
    assert literal.__origin__ is Literal
    assert set(get_args(literal)) == set(NS_COEFFICIENTS)


@pytest.mark.parametrize("coefficient_type", list(NS_COEFFICIENTS))
def test_the_newton_schulz_iterations_are_valid(coefficient_type: str) -> None:
    # the format of ns_steps_and_coefficients
    Muon.Config(lr=0.02, ns_steps_and_coefficients=NS_COEFFICIENTS[coefficient_type])
