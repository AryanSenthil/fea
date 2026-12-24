"""The .dat reader on hand-made text in CalculiX 2.24's layout."""

from __future__ import annotations

import numpy as np
import pytest

from fea.ccx.dat import ALL_CONTACT, parse_dat_text, read_dat
from fea.core.errors import SolverError

STATIC = """
                        S T E P       1


                                INCREMENT     1


 forces (fx,fy,fz) for set FIX and time  0.1000000E+01

         1 -7.500000E+00 -7.500000E+00 -2.500000E+01
         2  7.500000E+00-7.500000E+00-2.500000E+01
        40  1.000000E+100 7.500000E+00 -2.500000E+01

 total force (fx,fy,fz) for set FIX and time  0.1000000E+01

        4.440892E-15 -6.217249E-15 -1.000000E+02

 stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  0.1000000E+01

         7   1  1.000000E+07  2.000000E+00  3.000000E+00  4.000000E+00  5.000000E+00  6.000000E+00
         7   2  1.100000E+07  2.000000E+00  3.000000E+00  4.000000E+00  5.000000E+00  6.000000E+00

 total internal energy for set EALL and time  0.1000000E+01

        2.500000E+00

                                INCREMENT     2


 total force (fx,fy,fz) for set FIX and time  0.2000000E+01

       -2.000000E+02  0.000000E+00  0.000000E+00

 heat flux at the integration points for set SF1 and time  0.2000000E+01

        el  fa  int heat flux q and             coordinates

         3   1   1  5.000000E+03  0.000000E+00  1.666667E-02  8.333333E-03
         3   1   2  5.000000E+03  0.000000E+00  4.166667E-02  3.333333E-02

 total surface flux (q) for set SF1 and time  0.2000000E+01

  5.000000E+01



 statistics for surface set SF1 and time  0.2000000E+01

   total surface force (fx,fy,fz) and moment about the origin(mx,my,mz)

   -9.999900E+04 -6.810429E-12 -6.676872E-13  2.172260E-13 -4.999950E+03  4.999950E+03

   center of gravity and mean normal

    0.000000E+00  5.000000E-02  5.000000E-02 -1.000000E+00  0.000000E+00  0.000000E+00

   moment about the center of gravity(mx,my,mz)

   -8.991110E-14  0.000000E+00 -2.728484E-12

   area, normal force (+ = tension), shear force (size), torque and bending moment (size)

    1.000000E-02  9.999900E+04  6.843080E-12  8.991110E-14  2.728484E-12

 contact stress (slave element+face,press,tang1,tang2) for all contact elements and time 0.2000000E+01

        25          1  5.000000E+05  0.000000E+00  0.000000E+00
        26          3  4.000000E+05  1.000000E+00  0.000000E+00
"""

EIGEN = """
                        S T E P       2


     E I G E N V A L U E   O U T P U T

 MODE NO    EIGENVALUE                       FREQUENCY
                                     REAL PART            IMAGINARY PART
                           (RAD/TIME)      (CYCLES/TIME     (RAD/TIME)

      1   0.2659189E+06   0.5156733E+03   0.8207195E+02   0.0000000E+00
      2   0.2662977E+06   0.5160404E+03   0.8213039E+02   0.0000000E+00

     P A R T I C I P A T I O N   F A C T O R S

MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION

      1   0.2528342E-12   0.4878340E+01  -0.4878340E+01  -0.4878347E+00   0.3555372E+01   0.3555372E+01
      2  -0.2965884E-03   0.4877851E+01   0.4877851E+01  -0.4112148E-09  -0.3555276E+01   0.3555276E+01

     E F F E C T I V E   M O D A L   M A S S

MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION

      1   0.6392514E-25   0.2379820E+02   0.2379820E+02   0.2379827E+00   0.1264067E+02   0.1264067E+02
      2   0.8796466E-07   0.2379343E+02   0.2379343E+02   0.1690976E-18   0.1263999E+02   0.1263999E+02
TOTAL     0.8796466E-07   0.4759163E+02   0.4759163E+02   0.2379827E+00   0.2528066E+02   0.2528066E+02

     T O T A L   E F F E C T I V E   M A S S

           X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION

          0.7634359E+02   0.7634359E+02   0.7634359E+02   0.5082116E+00   0.2625411E+02   0.2625411E+02


     F R A C T I O N   O F   T O T A L S

           X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION

          0.1152229E-08   0.6233872E+00   0.6233872E+00   0.4682802E+00   0.9629215E+00   0.9629215E+00


                    E I G E N V A L U E    N U M B E R     2


 displacements (vx,vy,vz) for set PRN and time  0.2000000E+01

         2  0.000000E+00  0.000000E+00  3.803875E-03

                        S T E P       3


     B U C K L I N G   F A C T O R   O U T P U T

 MODE NO       BUCKLING
                FACTOR

      1   0.4126496E+03
      2   0.4130445E+03
"""


def test_node_tables_totals_and_glued_fields():
    dat = parse_dat_text(STATIC)
    (forces,) = dat.find("forces")
    assert (forces.step, forces.increment, forces.set_name, forces.time) == (1, 1, "FIX", 1.0)
    assert forces.id_columns == ("node",) and forces.columns == ("fx", "fy", "fz") and not forces.total
    assert forces.ids[:, 0].tolist() == [1, 2, 40]
    # row 2 has glued fields, row 3 a 3-digit exponent that pushes the next field
    assert forces.values.tolist() == [[-7.5, -7.5, -25.0], [7.5, -7.5, -25.0], [1e100, 7.5, -25.0]]
    totals = dat.find("total force", set_name="FIX")
    assert [t.increment for t in totals] == [1, 2] and [t.time for t in totals] == [1.0, 2.0]
    assert totals[0].total and totals[0].ids.shape == (1, 0)
    assert totals[1].values.tolist() == [[-200.0, 0.0, 0.0]]
    (energy,) = dat.find("total internal energy")
    assert energy.columns == ("value",) and energy.values[0, 0] == 2.5


def test_element_and_surface_tables():
    dat = parse_dat_text(STATIC)
    (s,) = dat.find("stresses")
    assert s.id_columns == ("elem", "integ.pnt.")
    assert s.columns == ("sxx", "syy", "szz", "sxy", "sxz", "syz")  # .dat order differs from .frd
    assert s.ids.tolist() == [[7, 1], [7, 2]] and s.column("sxx").tolist() == [1e7, 1.1e7]
    with pytest.raises(KeyError):
        s.column("szx")
    (hf,) = dat.find("heat flux at the integration points")
    assert hf.id_columns == ("el", "fa", "int") and hf.columns == ("q", "x", "y", "z")
    (flux,) = dat.find("total surface flux")
    assert flux.total and flux.values[0, 0] == 50.0
    (sec,) = dat.find("area and section forces")
    assert sec.columns == ("area", "normal_force", "shear_force", "torque", "bending_moment")
    assert sec.values[0, 1] == pytest.approx(9.9999e4)
    assert len(dat.find(set_name="SF1", step=1)) == 6
    (c,) = dat.find("contact stress")
    assert c.set_name == ALL_CONTACT and c.id_columns == ("slave element", "face")
    assert c.columns == ("press", "tang1", "tang2") and c.ids.tolist() == [[25, 1], [26, 3]]
    assert not dat.warnings


def test_eigen_and_buckling_output():
    dat = parse_dat_text(EIGEN)
    (m,) = dat.modes
    assert m.step == 2 and m.mode.tolist() == [1, 2]
    assert m.frequency.tolist() == [82.07195, 82.13039]
    assert m.participation.shape == (2, 6) and m.participation[0, 2] == -4.87834
    assert m.effective_mass.shape == (2, 6) and m.effective_mass_sum[1] == 47.59163
    assert m.total_effective_mass[0] == 76.34359 and m.mass_fraction[1] == 0.6233872
    (disp,) = dat.find("displacements")
    assert disp.mode == 2 and disp.step == 2
    (b,) = dat.buckling
    assert b.step == 3 and b.mode.tolist() == [1, 2] and b.factor.tolist() == [412.6496, 413.0445]
    assert not dat.warnings


def test_missing_file(tmp_path):
    with pytest.raises(SolverError) as err:
        read_dat(tmp_path / "none.dat")
    assert err.value.code == "dat_missing"


def test_unknown_lines_are_reported_not_fatal():
    dat = parse_dat_text(" something CalculiX never wrote\n" + STATIC)
    assert dat.warnings and len(dat.find("forces")) == 1
    assert np.isfinite(dat.find("forces")[0].values).all()
