"""The table of the film options: complete, true to the solver, and cheap to import."""

import inspect
import subprocess
import sys

import pytest

from fea.cooling.coupling import iterate_film
from fea.cooling.extras import EXTRA_OPTIONS
from fea.cooling.study import EXTRA_DEFAULTS, _options
from fea.core.study import CoolingEnvironment, SolverOptions, StudySpec


def test_the_table_holds_every_option_and_the_defaults_of_the_solver():
    assert EXTRA_DEFAULTS == {name: default for name, (default, _) in EXTRA_OPTIONS.items()}
    solver = inspect.signature(iterate_film).parameters
    for name in ("tolerance", "max_iterations", "relaxation"):
        assert EXTRA_OPTIONS[f"film_{name}"][0] == solver[name].default


def test_giving_every_default_changes_nothing():
    def options(**extra):
        return _options(StudySpec(name="c", type="electronics_cooling", materials=[], environment=CoolingEnvironment(), solver=SolverOptions(extra=extra)))

    assert options(**{name: default for name, (default, _) in EXTRA_OPTIONS.items() if default is not None}) == options()


@pytest.mark.parametrize("name", sorted(EXTRA_OPTIONS))
def test_every_option_has_one_line_that_says_what_it_does(name):
    default, meaning = EXTRA_OPTIONS[name]
    assert 20 < len(meaning) < 260 and "\n" not in meaning and meaning.endswith(".")
    assert default is not None or "Not given:" in meaning


def test_reading_the_table_loads_no_numerical_package():
    code = ("import sys; from fea.cooling.extras import EXTRA_OPTIONS; "
            "print(sorted({'numpy', 'scipy', 'pydantic', 'warp', 'cupy', 'fea.core.study'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
