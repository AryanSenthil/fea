"""Citations the cases share. Pages marked free were read by this build's research pass on 2026-12-21."""

from __future__ import annotations

from .base import Citation

NAFEMS_TNSB = Citation(
    document="NAFEMS, The Standard NAFEMS Benchmarks (TNSB), Rev. 3, 1990 (publication P18)",
    access="paid",
    url="https://nafems.org/publications/resource_center/p18",
    note="the original definition; targets were read from the free restatements cited on each target",
)
NAFEMS_R0015 = Citation(
    document="NAFEMS R0015, Selected Benchmarks for Natural Frequency Analysis (1987)",
    access="paid",
    url="https://nafems.org/publications/resource_center/r0015",
    note="the original definition; targets were read from the free restatements cited on each target",
)


def abaqus_bmk(problem: str, url: str) -> Citation:
    """A page of the Abaqus Benchmarks Guide on a public university mirror."""
    return Citation(document="Abaqus Benchmarks Guide, NAFEMS section (public mirror)", section=problem,
                    access="free", url=url)


ABQ_LE1 = abaqus_bmk("LE1 elliptic membrane", "https://ceae-server.colorado.edu/v2016/books/bmk/ch04s02anf01.html")
ABQ_LE10 = abaqus_bmk("LE10 thick plate pressure", "https://ceae-server.colorado.edu/v2016/books/bmk/ch04s02anf10.html")
ABQ_LE11 = abaqus_bmk("LE11 solid cylinder/taper/sphere, temperature",
                      "https://ceae-server.colorado.edu/v2016/books/bmk/ch04s02anf11.html")
ABQ_FV52 = abaqus_bmk("FV52 simply supported solid square plate",
                      "https://abaqus.uclouvain.be/English/SIMACAEBMKRefMap/simabmk-c-fv52.htm")
ABQ_FV32 = abaqus_bmk("FV32 cantilevered tapered membrane",
                      "https://abaqus.uclouvain.be/English/SIMACAEBMKRefMap/simabmk-c-fv32.htm")

TIMOSHENKO_GOODIER = Citation(document="Timoshenko and Goodier, Theory of Elasticity, 3rd ed. (1970)", access="paid")
TIMOSHENKO_GERE = Citation(document="Timoshenko and Gere, Theory of Elastic Stability, 2nd ed. (1961)", access="paid")
BEAM_THEORY = Citation(
    document="Euler-Bernoulli beam theory (any strength-of-materials text, e.g. Timoshenko, Strength of Materials)",
    access="paid",
    note="closed form evaluated in code",
)
SAP2000_4002 = Citation(
    document="CSI SAP2000 Software Verification, Example 4-002 (thick-walled cylinder, MacNeal-Harder)",
    access="free",
    url="https://docs.csiamerica.com/manuals/sap2000/Verification/Analysis/Asolids/Problem%204-002.pdf",
)
MACNEAL_HARDER = Citation(
    document="MacNeal and Harder, A proposed standard set of problems to test finite element accuracy, "
    "Finite Elements in Analysis and Design 1 (1985) 3-20",
    section="thick-walled cylinder, Fig. 10 and Table 5",
    access="paid",
)
HEAT_CONDUCTION = Citation(
    document="One-dimensional steady conduction and extended-surface (fin) theory, e.g. Incropera et al., "
    "Fundamentals of Heat and Mass Transfer, chapters 3.1-3.6",
    access="paid",
    note="closed form evaluated in code",
)
TRANSIENT_CONDUCTION = Citation(
    document="Transient conduction, e.g. Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2007), "
    "chapter 5",
    access="paid",
    note="closed form evaluated in code",
)
FREE_CONVECTION = Citation(
    document="Free convection on a vertical plate with radiation to large surroundings, e.g. Incropera et al., "
    "Fundamentals of Heat and Mass Transfer, 6th ed. (2007)",
    section="eq. 9.26 (Churchill and Chu), example 9.2, Table A.4 (air)",
    access="paid",
    note="correlation and energy balance evaluated in code with the air properties of the table",
)
FORCED_CONVECTION = Citation(
    document="Laminar flow along a flat plate, e.g. Incropera et al., Fundamentals of Heat and Mass Transfer, "
    "6th ed. (2007)",
    section="eq. 7.30 (average Nusselt number), Table A.4 (air)",
    access="paid",
    note="correlation evaluated in code with the air properties of the table",
)
THERMOELASTICITY = Citation(
    document="Linear thermoelasticity, uniform temperature change (e.g. Timoshenko and Goodier, ch. 13)",
    access="paid",
    note="closed form evaluated in code",
)
