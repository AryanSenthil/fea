"""Defects of the .dat reader found in review: damaged rows, integer totals, mode order, headings, exponents."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from test_frd_decks import CONTACT_P, contact_run, model_deck, run_ccx

from fea.ccx.dat import parse_dat_text, read_dat
from fea.core.testing import box_mesh

FORCES = " forces (fx,fy,fz) for set FIX and time  0.1000000E+01\n\n"
EIGEN_HEAD = "     E I G E N V A L U E   O U T P U T\n\n MODE NO    EIGENVALUE                       FREQUENCY\n\n"
PARTICIPATION = "     P A R T I C I P A T I O N   F A C T O R S\n\nMODE NO.   X-COMPONENT     Y-COMPONENT\n\n"
EFFECTIVE = "     E F F E C T I V E   M O D A L   M A S S\n\nMODE NO.   X-COMPONENT     Y-COMPONENT\n\n"
TWO_MODES = "      1   0.4E+05   0.2E+03   0.3E+02   0.0E+00\n      2   0.9E+05   0.3E+03   0.5E+02   0.0E+00\n\n"


# ------------------------------------------------------------------ damaged rows
def test_overflowed_field_does_not_hang_the_reader():
    """The old row pattern tried exponentially many splits of a long row before it gave up on the ``*`` field."""
    row = "         1   1" + "  1.000000E+00" * 5 + " *************\n"
    code = ("from fea.ccx.dat import parse_dat_text\n"
            f"text = ' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  0.1000000E+01\\n\\n' + {row!r}\n"
            "t = parse_dat_text(text).tables[0]\n"
            "print(t.ids.tolist(), t.values.tolist())\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert done.stdout.strip() == "[[1, 1]] [[1.0, 1.0, 1.0, 1.0, 1.0, nan]]"


def test_text_after_a_long_run_of_digits_does_not_hang_the_reader():
    code = "from fea.ccx.dat import parse_dat_text\nprint(len(parse_dat_text('1' * 4000 + ' x\\n').tables))\n"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert done.stdout.strip() == "0"


def test_rows_after_a_damaged_row_are_kept():
    dat = parse_dat_text(FORCES + "         1  1.0  2.0  3.0\n         2 *****  2.0  3.0\n         3  4.0  5.0  6.0\n")
    (t,) = dat.tables
    assert t.ids[:, 0].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(t.values, [[1.0, 2.0, 3.0], [np.nan, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert len(dat.warnings) == 1 and "line 4" in dat.warnings[0]


def test_a_short_row_costs_only_itself():
    """A row that lost a column cannot say which one: its values are NaN, the complete rows stay complete."""
    dat = parse_dat_text(FORCES + "         1 10.0 20.0 30.0\n         2 40.0 50.0\n")
    (t,) = dat.tables
    assert t.columns == ("fx", "fy", "fz") and t.ids[:, 0].tolist() == [1, 2]
    np.testing.assert_array_equal(t.values, [[10.0, 20.0, 30.0], [np.nan] * 3])
    assert any("line 4" in w for w in dat.warnings)
    # the short row first must not set the width of the table either
    (t,) = parse_dat_text(FORCES + "         1 10.0 20.0\n         2 40.0 50.0 60.0\n").tables
    np.testing.assert_array_equal(t.values, [[np.nan] * 3, [40.0, 50.0, 60.0]])


def test_a_row_that_lost_its_node_number_is_left_out():
    dat = parse_dat_text(FORCES + "         1 10.0 20.0 30.0\n ********** 40.0 50.0 60.0\n")
    (t,) = dat.tables
    assert t.ids[:, 0].tolist() == [1] and any("line 4" in w for w in dat.warnings)


# ------------------------------------------------------------------ what a column is
def test_integer_looking_totals_are_values():
    (t,) = parse_dat_text(" total force (fx,fy,fz) for set FIX and time 1.0\n\n 0 0 0\n").tables
    assert t.total and t.id_columns == () and t.ids.shape == (1, 0)
    assert t.columns == ("fx", "fy", "fz") and t.values.tolist() == [[0.0, 0.0, 0.0]]


def test_integer_looking_values_are_not_ids():
    (t,) = parse_dat_text(FORCES + "         7 0 0 0\n         8 1 2 3\n").tables
    assert t.id_columns == ("node",) and t.ids[:, 0].tolist() == [7, 8]
    assert t.values.tolist() == [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]


def test_plastic_strain_header_without_a_space():
    text = (" equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time  0.5000000E+00\n\n"
            "         1   1  0.000000E+00\n         1   2  1.250000E-03\n")
    dat = parse_dat_text(text)
    (t,) = dat.find("equivalent plastic strain", set_name="EALL")
    assert t.id_columns == ("elem", "integ.pnt.") and t.columns == ("pe",) and t.time == 0.5
    assert t.ids.tolist() == [[1, 1], [1, 2]] and t.values[:, 0].tolist() == [0.0, 1.25e-3]
    assert not dat.warnings


def test_three_digit_exponents_are_one_number():
    """Fortran drops the E when the exponent needs three digits: ``-1.234568-120`` is one value, not two."""
    (t,) = parse_dat_text(FORCES + "        13 -1.234568-120  2.500000+101 -3.500000E-20\n").tables
    assert t.columns == ("fx", "fy", "fz")
    assert t.values.tolist() == [[-1.234568e-120, 2.5e101, -3.5e-20]]


def test_glued_fields_still_split():
    (t,) = parse_dat_text(FORCES + "         1-1.000000E-10-2.000000-120 3.000000E+00\n").tables
    assert t.values.tolist() == [[-1e-10, -2e-120, 3.0]]


# ------------------------------------------------------------------ eigenvalue output
def test_modal_tables_are_matched_by_mode_number():
    rows = "  2  20.  0.  0.  0.  0.  0.\n  1  10.  0.  0.  0.  0.  0.\n\n"
    dat = parse_dat_text(EIGEN_HEAD + TWO_MODES + PARTICIPATION + rows + EFFECTIVE + rows)
    (m,) = dat.modes
    assert m.participation[:, 0].tolist() == [10.0, 20.0] and m.effective_mass[:, 0].tolist() == [10.0, 20.0]


def test_a_missing_modal_row_is_nan_and_said():
    dat = parse_dat_text(EIGEN_HEAD + TWO_MODES + PARTICIPATION + "  2  20.  0.  0.  0.  0.  0.\n\n")
    (m,) = dat.modes
    assert np.isnan(m.participation[0]).all() and m.participation[1, 0] == 20.0
    assert any("mode" in w and "1" in w for w in dat.warnings)


def test_a_table_without_rows_does_not_take_the_next_one():
    dat = parse_dat_text("     E I G E N V A L U E   O U T P U T\n\n" + PARTICIPATION + "  1  10.  20.  30.  40.  50.  60.\n")
    assert dat.modes == [] and any("eigenvalue table" in w for w in dat.warnings)
    dat = parse_dat_text("     B U C K L I N G   F A C T O R   O U T P U T\n\n                        S T E P       2\n\n"
                         + EIGEN_HEAD + TWO_MODES)
    assert [len(b.mode) for b in dat.buckling] in ([], [0]) and [m.step for m in dat.modes] == [2]


def test_short_eigenvalue_rows_are_reported():
    dat = parse_dat_text(EIGEN_HEAD + "      1   100.0   10.0   1.591549\n")
    assert dat.modes == [] and any("eigenvalue" in w and "line 5" in w for w in dat.warnings)
    dat = parse_dat_text(EIGEN_HEAD + TWO_MODES.rstrip("\n") + "\n      3   0.1E+06   0.3E+03\n")
    assert dat.modes[0].mode.tolist() == [1, 2] and any("line 7" in w for w in dat.warnings)
    dat = parse_dat_text("     B U C K L I N G   F A C T O R   O U T P U T\n\n MODE NO       BUCKLING\n                FACTOR\n\n"
                         "      1   0.4126496E+03\n      2\n")
    assert dat.buckling[0].factor.tolist() == [412.6496] and any("line 7" in w for w in dat.warnings)


# ------------------------------------------------------------------ contact force totals
CONTACT_FORCES = """ statistics for slave set SF11, master set SF6 and time  0.1000000E+01

   total surface force (fx,fy,fz) and moment about the origin (mx,my,mz)

    1.000000E+00  2.000000E+00 -3.000000E+03  4.000000E+00  5.000000E+00  6.000000E+00

   center of gravity and mean normal

    5.000000E-02  5.000000E-02  1.000000E-01  0.000000E+00  0.000000E+00  1.000000E+00

   moment about the center of gravity(mx,my,mz)

    7.000000E+00  8.000000E+00  9.000000E+00

   area,  normal force (+ = tension) and shear force (size)

    1.000000E-02 -3.000000E+03  2.236068E+00
"""


def test_contact_force_totals_are_read():
    """``*CONTACT PRINT`` CF, which this engine's own contact steps ask for (``fea.ccx.contact``)."""
    dat = parse_dat_text(CONTACT_FORCES)
    assert not dat.warnings
    (force,) = dat.find("surface force and moment", set_name="SF11/SF6")
    assert force.total and force.column("fz")[0] == -3000.0 and force.column("mz")[0] == 6.0
    (area,) = dat.find("area and section forces", set_name="SF11/SF6")
    assert area.columns == ("area", "normal_force", "shear_force") and area.values[0, 1] == -3000.0


# ------------------------------------------------------------------ on CalculiX files
@pytest.mark.ccx
def test_every_print_table_of_a_plastic_run_is_understood():
    """All the ``*NODE PRINT`` / ``*EL PRINT`` / ``*SECTION PRINT`` tables of a solid, one plastic step."""
    mesh = box_mesh((1.0, 0.1, 0.2), (3, 1, 1))
    prints = ("*NODE PRINT, NSET=NF2, TOTALS=YES\nU,RF\n*EL PRINT, ELSET=EALL, TOTALS=YES\n"
              "S,E,ME,PEEQ,ENER,ELSE,EVOL,EMAS,COORD\n*SECTION PRINT, SURFACE=SF2, NAME=SP1\nSOF\n*END STEP\n")
    deck = model_deck(mesh, material="*MATERIAL, NAME=MAT1\n*ELASTIC\n2.E11,0.3\n*PLASTIC\n1.E8,0.\n4.E8,0.1\n*DENSITY\n7800.") + (
        "*BOUNDARY\nNF1,1,1\nNF3,2,2\nNF5,3,3\n*STEP, INC=100\n*STATIC\n1.,1.\n*DSLOAD\nSF2,P,-1.5E8\n" + prints)
    dat = read_dat(run_ccx("review_prints", deck, mesh).dat)
    assert not dat.warnings
    (pe,) = dat.find("equivalent plastic strain", set_name="EALL")
    assert pe.ids.shape == (mesh.n_tets * 4, 2)
    np.testing.assert_allclose(pe.column("pe"), 0.1 * 0.5 / 3.0, rtol=1e-6)  # 150 MPa on the 100 -> 400 MPa line
    (volume,) = dat.find("volume")
    assert volume.id_columns == ("element",) and volume.ids[:, 0].tolist() == list(range(1, mesh.n_tets + 1))
    (total,) = dat.find("total volume")
    assert total.total and total.values[0, 0] == pytest.approx(0.02, rel=1e-6)
    (cg,) = dat.find("center of gravity", set_name="EALL")
    assert cg.total and cg.values[0].tolist() == pytest.approx([0.5, 0.05, 0.1])


@pytest.mark.ccx
def test_number_of_contact_elements_is_a_value():
    """``CNUM`` is one integer without an id: it is the value of the table."""
    run = contact_run()
    deck = (run.folder / f"{run.name}.inp").read_text(encoding="ascii")
    deck = deck.replace("*CONTACT PRINT\nCSTR, CDIS\n", "*CONTACT PRINT\nCSTR, CNUM\n*CONTACT PRINT, SLAVE=SF11, MASTER=SF6\nCF\n")
    dat = read_dat(run_ccx("review_cnum", deck, run.mesh).dat)
    assert not dat.warnings
    counts = dat.find("total number of contact elements")
    assert len(counts) == 2 and all(t.total and t.ids.shape == (1, 0) for t in counts)
    assert counts[-1].values[0, 0] == len(dat.find("contact stress")[-1].ids)
    normal = dat.find("area and section forces", set_name="SF11/SF6")[-1].column("normal_force")[0]
    top = run.mesh.face_area(12) if hasattr(run.mesh, "face_area") else None
    if top is not None:
        assert abs(normal) == pytest.approx(CONTACT_P * top, rel=1e-3)
