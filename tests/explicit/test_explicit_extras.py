"""The table of the ``explicit_`` options: complete, true to the engine, and cheap to import."""

import dataclasses
import subprocess
import sys

import pytest
from test_impact_study import FLOOR, event

from fea.core.study import SolverOptions
from fea.explicit.contact import ContactOptions
from fea.explicit.extras import EXTRA_OPTIONS
from fea.explicit.options import ExplicitOptions
from fea.explicit.study import explicit_options
from fea.explicit.study_plan import option_names, plan_study

CONTACT = {f.name: getattr(ContactOptions(), f.name) for f in dataclasses.fields(ContactOptions)}


def test_the_table_holds_every_option_and_the_defaults_of_the_engine():
    assert sorted(EXTRA_OPTIONS) == option_names()
    assert {name.removeprefix("explicit_contact_"): default for name, (default, _) in EXTRA_OPTIONS.items()
            if name.startswith("explicit_contact_")} == CONTACT
    engine = ExplicitOptions()
    for name in ("dt_safety", "energy_balance_limit", "max_chunk_steps", "store_ip_fields", "peak_stress", "energy_interval", "mass_scaling_dt"):
        assert EXTRA_OPTIONS[f"explicit_{name}"][0] == getattr(engine, name), name
    assert EXTRA_OPTIONS["explicit_bulk_viscosity"][0] == (engine.bulk_viscosity_linear, engine.bulk_viscosity_quadratic)


def test_giving_every_default_changes_nothing():
    given = {name: default for name, (default, _) in EXTRA_OPTIONS.items() if default is not None}
    bare = event(rigid_walls=[FLOOR])
    full = bare.model_copy(update={"solver": SolverOptions(extra={**given, "explicit_rigid_walls": [FLOOR]})})
    a, b = plan_study(bare), plan_study(full)
    assert not a.problems and not b.problems and explicit_options(bare, a) == explicit_options(full, b)
    contact = {name: value for name, value in b.options.items() if name.startswith("explicit_contact_") and value is not None}
    assert ContactOptions(**{name.removeprefix("explicit_contact_"): value for name, value in contact.items()}) == ContactOptions()


@pytest.mark.parametrize("name", sorted(EXTRA_OPTIONS))
def test_every_option_has_one_line_that_says_what_it_does(name):
    default, meaning = EXTRA_OPTIONS[name]
    assert 20 < len(meaning) < 260 and "\n" not in meaning and meaning.endswith(".")
    assert default is not None or "Not given:" in meaning


def test_reading_the_table_loads_no_numerical_package():
    code = ("import sys; from fea.explicit.extras import EXTRA_OPTIONS; "
            "print(sorted({'numpy', 'scipy', 'pydantic', 'warp', 'cupy', 'fea.core.study'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
