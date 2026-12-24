"""Read the printed tables of a CalculiX ``.dat`` file into NumPy arrays.

What CalculiX 2.24 prints (confirmed on its files):

* ``S T E P n`` and ``INCREMENT n`` headings, and ``E I G E N V A L U E    N U M B E R n`` before the prints
  of mode n in a ``*FREQUENCY`` step.
* ``*NODE PRINT`` / ``*EL PRINT`` tables: a header such as
  ``forces (fx,fy,fz) for set NF1 and time  0.1000000E+01``, a blank line, then one row per node (node id,
  values) or per integration point (element id, point, values). With ``TOTALS=YES|ONLY`` a
  ``total force (fx,fy,fz) for set ...`` table with one row and no id follows.
  Element stresses are printed in the order sxx, syy, szz, sxy, sxz, syz (not the .frd order).
* ``*SECTION PRINT``: ``statistics for surface set ...`` with four small tables, and for heat transfer
  ``heat flux at the integration points for set ...`` and ``total surface flux (q) for set ...``.
* ``*FREQUENCY``: eigenvalue table (eigenvalue, omega [rad/time], frequency [cycles/time], imaginary part),
  participation factors, effective modal mass (with a TOTAL row), total effective mass, fraction of totals.
* ``*BUCKLE``: mode number and buckling factor.

* ``*CONTACT PRINT``: tables per contact element, ``total number of contact elements``, and for ``CF``
  ``statistics for slave set ..., master set ...`` with the same four small tables as ``*SECTION PRINT``.

Numbers are found with a tokenizer, never by splitting on blanks alone, so glued fields such as
``1.000000E+00-2.000000E+00`` read as two values and ``-1.234568-120`` (Fortran drops the E of a three-digit
exponent) as one. A field of asterisks (a number that did not fit) is NaN.

Damaged rows never move values to other rows or columns: a row with the wrong number of values keeps its ids
and gets NaN values, a row without readable ids is left out, and both are named in ``DatData.warnings``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fea.core.errors import NotSupportedError, SolverError
from fea.core.mesh import Mesh

log = logging.getLogger(__name__)

#: One printed number, matched at a position (never searched). An exponent of three digits has no E; the digits of
#: an exponent end where a glued next field ("2.5...") starts. Asterisks are a field that was too narrow.
_NUM_RE = re.compile(
    r"[+-]?(?:\d+\.\d*|\.\d+)(?:[EeDd][+-]?(?:\d{1,3}(?=\d\.)|\d+)|[+-]\d{3}(?![\d.]))?"
    r"|[+-]?\d+(?:[EeDd][+-]?\d+)?"
    r"|[+-]?(?:nan|NaN|NAN|inf|Inf|INF)[A-Za-z]*(?:\(\w*\))?"
    r"|\*+"
)
_BARE_EXPONENT_RE = re.compile(r"(?<=[\d.])(?=[+-]\d{3}$)")
_ROW_START_RE = re.compile(r"\s*(?:[+-]?\.?\d|\*)")
_STEP_RE = re.compile(r"^\s*S T E P\s+(\d+)\s*$")
_INC_RE = re.compile(r"^\s*INCREMENT\s+(\d+)\s*$")
_MODE_RE = re.compile(r"^\s*E I G E N V A L U E\s+N U M B E R\s+(\d+)\s*$")
_TABLE_RE = re.compile(
    r"^\s*(?P<desc>\S.*?)(?:\s+|(?<=\)))for "  # the plastic strain header has no blank: "...,pe)for set EALL"
    r"(?:(?:(?:surface )?set (?P<set>\S+)|slave set (?P<slave>\S+), master set (?P<master>\S+)|all contact elements)"
    r" and )?time\s+(?P<time>\S+)\s*$"
)
#: ``set_name`` of the contact prints, which CalculiX writes "for all contact elements" (or for no set at all).
ALL_CONTACT = "ALL_CONTACT_ELEMENTS"
_SPACED = {
    "eigen": "E I G E N V A L U E   O U T P U T",
    "participation": "P A R T I C I P A T I O N   F A C T O R S",
    "effective": "E F F E C T I V E   M O D A L   M A S S",
    "total_effective": "T O T A L   E F F E C T I V E   M A S S",
    "fraction": "F R A C T I O N   O F   T O T A L S",
    "buckling": "B U C K L I N G   F A C T O R   O U T P U T",
}
#: Column names of tables whose header does not name them.
KNOWN_COLUMNS = {
    "heat flux at the integration points": ("q", "x", "y", "z"),
}
#: Names in a header's parentheses that are ids, printed before the values (every header of CalculiX 2.24).
ID_NAMES = ("elem", "element", "integ.pnt.", "slave node", "slave element+face")
#: Tables of one row without an id are "center of gravity" and those whose name starts with "total", except these
#: two nodal quantities of fluid runs.
NODAL_TOTALS = ("total temperatures", "total pressures")
#: The four tables of ``statistics for surface set``: header prefix -> (table name, columns).
#: ``*CONTACT PRINT`` CF prints three of the five section forces, under a header with an extra blank.
SECTION_TABLES = {
    "total surface force": ("surface force and moment", ("fx", "fy", "fz", "mx", "my", "mz")),
    "center of gravity and mean normal": ("center of gravity and mean normal", ("x", "y", "z", "nx", "ny", "nz")),
    "moment about the center of gravity": ("moment about the center of gravity", ("mx", "my", "mz")),
    "area,  normal force": ("area and section forces", ("area", "normal_force", "shear_force")),
    "area, normal force": ("area and section forces",
                           ("area", "normal_force", "shear_force", "torque", "bending_moment")),
}
DIRECTIONS = ("x", "y", "z", "rx", "ry", "rz")
#: ``*EL PRINT`` stress columns (sxx, syy, szz, sxy, sxz, syz) -> STRESS_COMPONENTS order (xx, yy, zz, xy, yz, zx).
DAT_STRESS_TO_CONTRACT = (0, 1, 2, 3, 5, 4)
#: CalculiX C3D10 integration point k is point ``CCX_C3D10_IP_ORDER[k]`` of ``fea.fem.shape.tet_rule(4)``.
#: Measured from ``*EL PRINT`` COORD output (tests/ccx/test_dat_ccx.py): the orders are the same.
CCX_C3D10_IP_ORDER = (0, 1, 2, 3)


@dataclass(eq=False)
class DatTable:
    """One printed table."""

    name: str  # header text before the column list, e.g. "forces", "total force", "stresses"
    set_name: str  # "<slave>/<master>" for the contact force totals, ALL_CONTACT_ELEMENTS for other contact prints
    step: int
    increment: int | None  # None when the file prints no INCREMENT heading for this table
    mode: int | None  # eigenmode the table belongs to, inside a *FREQUENCY step
    time: float
    total: bool  # a TOTALS row (or a section statistic) rather than one row per node or point
    id_columns: tuple[str, ...]  # e.g. ("node",), ("elem", "integ.pnt."), ()
    columns: tuple[str, ...]  # value column names
    ids: np.ndarray  # (n, len(id_columns)) int64
    values: np.ndarray  # (n, len(columns)) float64
    header: str = ""

    def column(self, name: str) -> np.ndarray:
        """One value column by name."""
        try:
            return self.values[:, self.columns.index(name)]
        except ValueError:
            raise KeyError(f"table {self.name!r} has no column {name!r}; it has {self.columns}") from None


@dataclass(eq=False)
class DatModes:
    """Eigenvalue output of one ``*FREQUENCY`` step."""

    step: int
    mode: np.ndarray  # (n,) int64
    eigenvalue: np.ndarray  # (n,) omega^2
    omega: np.ndarray  # (n,) rad/time, real part
    frequency: np.ndarray  # (n,) cycles/time (Hz in SI)
    omega_imag: np.ndarray  # (n,) rad/time
    participation: np.ndarray | None = None  # (n, 6) x, y, z, rx, ry, rz
    effective_mass: np.ndarray | None = None  # (n, 6)
    effective_mass_sum: np.ndarray | None = None  # (6,) the TOTAL row of the effective modal mass table
    total_effective_mass: np.ndarray | None = None  # (6,)
    mass_fraction: np.ndarray | None = None  # (6,) sum over the computed modes / total


@dataclass(eq=False)
class DatBuckling:
    """Buckling factors of one ``*BUCKLE`` step."""

    step: int
    mode: np.ndarray  # (n,) int64
    factor: np.ndarray  # (n,)


@dataclass(eq=False)
class DatData:
    """Everything parsed from one ``.dat`` file."""

    path: str
    tables: list[DatTable] = field(default_factory=list)
    modes: list[DatModes] = field(default_factory=list)
    buckling: list[DatBuckling] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # run information, from the MultiSolver JSON only

    def find(self, name: str | None = None, *, set_name: str | None = None, step: int | None = None,
             total: bool | None = None, mode: int | None = None) -> list[DatTable]:
        """Tables matching every given filter (``name`` compares case-insensitively)."""
        return [
            t for t in self.tables
            if (name is None or t.name.lower() == name.lower()) and (set_name is None or t.set_name == set_name)
            and (step is None or t.step == step) and (total is None or t.total == total)
            and (mode is None or t.mode == mode)
        ]


def read_dat(path: str | Path) -> DatData:
    """Read a CalculiX ``.dat`` file."""
    path = Path(path)
    if not path.is_file():
        raise SolverError(f"the print file {path} does not exist", code="dat_missing",
                          hint="CalculiX writes the .dat file only when *NODE PRINT, *EL PRINT or an eigen step asks")
    return parse_dat_text(path.read_text(encoding="latin-1"), name=str(path))


def parse_dat_text(text: str, *, name: str = "<text>") -> DatData:
    """Parse the contents of a ``.dat`` file already in memory."""
    return _DatParser(text.splitlines(), name).run()


# ------------------------------------------------------------------------------------------- parsing
def _float(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        pass
    try:
        return float(_BARE_EXPONENT_RE.sub("e", token.replace("D", "E").replace("d", "e")))
    except ValueError:
        if "inf" in token.lower():
            return -np.inf if token.startswith("-") else np.inf
        return np.nan


def _floats(tokens: list[str]) -> list[float]:
    return [_float(t) for t in tokens]


def _row(line: str) -> list[float] | None:
    """The numbers of a line that holds nothing else, or None. One pass over the line, whatever is in it."""
    try:
        return [float(t) for t in line.split()] or None
    except ValueError:
        pass
    out, pos, end = [], 0, len(line)
    while True:
        while pos < end and line[pos].isspace():
            pos += 1
        if pos == end:
            return out or None
        m = _NUM_RE.match(line, pos)
        if m is None:
            return None
        out.append(_float(m.group()))
        pos = m.end()


def _one_row(name: str) -> bool:
    """Tables that print one row without an id."""
    return name == "center of gravity" or name.lower().startswith("total") and name not in NODAL_TOTALS


def _is_heading(line: str) -> bool:
    """A line that starts something new: the step, increment and mode headings and every table heading."""
    return bool(_STEP_RE.match(line) or _INC_RE.match(line) or _MODE_RE.match(line) or _TABLE_RE.match(line)
                or any(k in line for k in _SPACED.values()))


def _whole(values: list[float]) -> bool:
    return all(v == v and abs(v) != np.inf and v == int(v) for v in values)


def _names(desc: str) -> tuple[str, list[str]]:
    """Table name (text before the first parenthesis) and the names inside all parentheses."""
    name = desc.split("(", 1)[0].strip()
    names: list[str] = []
    for group in re.findall(r"\(([^()]*)\)", desc):
        names += [n.strip() for n in group.split(",") if n.strip()]
    return name, names


class _DatParser:
    def __init__(self, lines: list[str], name: str) -> None:
        self.lines = lines
        self.i = 0
        self.out = DatData(path=name)
        self.step = 0
        self.increment: int | None = None
        self.mode: int | None = None

    def run(self) -> DatData:
        lines = self.lines
        while self.i < len(lines):
            line = lines[self.i]
            self.i += 1
            s = line.strip()
            if not s:
                continue
            if m := _STEP_RE.match(line):
                self.step, self.increment, self.mode = int(m.group(1)), None, None
            elif m := _INC_RE.match(line):
                self.increment = int(m.group(1))
            elif m := _MODE_RE.match(line):
                self.mode = int(m.group(1))
            elif _SPACED["eigen"] in line:
                self._eigen()
            elif _SPACED["total_effective"] in line:
                self._mode_vector("total_effective_mass")
            elif _SPACED["participation"] in line:
                self._mode_matrix("participation")
            elif _SPACED["effective"] in line:
                self._mode_matrix("effective_mass")
            elif _SPACED["fraction"] in line:
                self._mode_vector("mass_fraction")
            elif _SPACED["buckling"] in line:
                self._buckling()
            elif m := _TABLE_RE.match(line):
                if m.group("desc").startswith("statistics"):
                    self._statistics(m)
                else:
                    self._table(m, line)
            elif _row(line) is None:
                self.out.warnings.append(f"line {self.i}: not understood: {s[:80]}")
        for w in self.out.warnings:
            log.debug("%s: %s", self.out.path, w)
        return self.out

    # ----------------------------------------------------------------- helpers
    def _rows(self) -> list[tuple[int, list[float] | None]]:
        """(line number, numbers) of the rows after the current position; None for a damaged row.

        Skips blank lines first and stops at the next blank line, heading or text. A line that starts like a
        number but holds something else is a damaged row, not the end of the table.
        """
        lines = self.lines
        while self.i < len(lines) and not lines[self.i].strip():
            self.i += 1
        rows: list[tuple[int, list[float] | None]] = []
        while self.i < len(lines):
            line = lines[self.i]
            if not line.strip():
                break
            values = _row(line)
            if values is None and (not _ROW_START_RE.match(line) or _is_heading(line)):
                break
            self.i += 1
            rows.append((self.i, values))
        return rows

    def _modal_rows(self, what: str, width: int) -> np.ndarray:
        """Rows of a modal table with exactly ``width`` numbers and a whole mode number first, (n, width)."""
        good = []
        for number, values in self._rows():
            if values is None or len(values) != width or not _whole(values[:1]):
                self.out.warnings.append(f"line {number}: {what} row left out, expected {width} numbers: "
                                         f"{self.lines[number - 1].strip()[:80]}")
            else:
                good.append(values)
        if not good:
            self.out.warnings.append(f"step {self.step}: {what} table without readable rows")
        return np.array(good, np.float64).reshape(-1, width)

    def _skip_to_rows(self, max_lines: int = 8) -> None:
        """Move past column-heading lines to the first numeric row, at most ``max_lines`` lines and never past the
        heading of the next table."""
        for _ in range(max_lines):
            if self.i >= len(self.lines):
                return
            line = self.lines[self.i]
            if _ROW_START_RE.match(line) or _is_heading(line):
                return
            self.i += 1

    # ----------------------------------------------------------------- eigen output
    def _eigen(self) -> None:
        self._skip_to_rows()
        a = self._modal_rows("eigenvalue", 5)
        if len(a):
            self.out.modes.append(DatModes(step=self.step, mode=a[:, 0].astype(np.int64), eigenvalue=a[:, 1],
                                           omega=a[:, 2], frequency=a[:, 3], omega_imag=a[:, 4]))

    def _current_modes(self) -> DatModes | None:
        if self.out.modes and self.out.modes[-1].step == self.step:
            return self.out.modes[-1]
        self.out.warnings.append(f"step {self.step}: modal table without an eigenvalue table")
        return None

    def _mode_matrix(self, attr: str) -> None:
        """A table of one row per mode; rows go to the mode they name, modes without a row are NaN.

        With a frequency range on ``*FREQUENCY`` the eigenvalue table lists the modes inside the range only, while
        these tables also list the modes below and above it, so the row number says nothing.
        """
        self._skip_to_rows()
        what = attr.replace("_", " ")
        a = self._modal_rows(what, 1 + len(DIRECTIONS))
        total = None
        if self.i < len(self.lines) and self.lines[self.i].strip().upper().startswith("TOTAL"):
            total = _row(self.lines[self.i].strip()[5:])
            self.i += 1
        modes = self._current_modes()
        if modes is None or not len(a):
            return
        row_of = {int(k): i for i, k in enumerate(a[:, 0])}
        out = np.full((len(modes.mode), len(DIRECTIONS)), np.nan)
        for i, k in enumerate(modes.mode.tolist()):
            if k in row_of:
                out[i] = a[row_of[k], 1:]
        if len(row_of) != len(a) or not set(row_of) >= set(modes.mode.tolist()):
            self.out.warnings.append(f"step {self.step}: {what} rows are for modes {a[:, 0].astype(int).tolist()[:20]}, "
                                     f"the eigenvalues for modes {modes.mode.tolist()[:20]}")
        setattr(modes, attr, out)
        if attr == "effective_mass" and total is not None and len(total) == len(DIRECTIONS):
            modes.effective_mass_sum = np.array(total, np.float64)

    def _mode_vector(self, attr: str) -> None:
        self._skip_to_rows()
        rows = self._rows()
        modes = self._current_modes()
        if modes is None or not rows:
            return
        number, values = rows[0]
        if values is None or len(values) != len(DIRECTIONS):
            self.out.warnings.append(f"line {number}: {attr.replace('_', ' ')} needs {len(DIRECTIONS)} numbers")
            return
        setattr(modes, attr, np.array(values, np.float64))

    def _buckling(self) -> None:
        self._skip_to_rows()
        a = self._modal_rows("buckling factor", 2)
        self.out.buckling.append(DatBuckling(step=self.step, mode=a[:, 0].astype(np.int64), factor=a[:, 1]))

    # ----------------------------------------------------------------- print tables
    @staticmethod
    def _set_name(m: re.Match) -> str:
        if m.group("slave"):
            return f"{m.group('slave')}/{m.group('master')}"
        return m.group("set") or ALL_CONTACT

    def _table(self, m: re.Match, header: str) -> None:
        name, names = _names(m.group("desc"))
        set_name, time = self._set_name(m), _float(m.group("time"))
        # optional column-heading line (heat flux at the integration points)
        sub: list[str] = []
        j = self.i
        while j < len(self.lines) and not self.lines[j].strip():
            j += 1
        if j < len(self.lines) and not _is_heading(self.lines[j]) and self.lines[j].strip()[:1].isalpha() \
                and len(self.lines[j].split()) >= 2 and _row(self.lines[j]) is None:
            sub = self.lines[j].split()
            self.i = j + 1
        rows = self._rows()
        good = [v for _, v in rows if v is not None]
        if not good:
            self.out.warnings.append(f"table {name!r} for set {set_name} has no rows")
            return
        id_names, val_names = self._column_names(name, names, sub, good)
        if names not in ([], ["values"]) and val_names[-1:] != tuple(names[-1:]):
            self.out.warnings.append(f"table {name!r} for set {set_name}: the header names {names}, the rows hold "
                                     f"{len(id_names) + len(val_names)} numbers")
        n_ids, width = len(id_names), len(id_names) + len(val_names)
        block = []
        for number, v in rows:
            whole = v is not None and len(v) >= n_ids and _whole(v[:n_ids])
            row = self.lines[number - 1]
            if whole and len(v) == width:
                block.append(v)
                if "*" in row:
                    self.out.warnings.append(f"line {number}: a number did not fit its field in table {name!r}, "
                                             f"read as NaN: {row.strip()[:80]}")
                continue
            ids = v[:n_ids] if whole else self._leading_ids(row, n_ids)
            if ids is None or not n_ids:
                self.out.warnings.append(f"line {number}: row of table {name!r} left out: {row.strip()[:80]}")
                continue
            block.append(ids + [np.nan] * (width - n_ids))
            self.out.warnings.append(f"line {number}: row of table {name!r} does not hold {width} numbers, its values "
                                     f"are NaN: {row.strip()[:80]}")
        a = np.array(block, np.float64).reshape(-1, width)
        self.out.tables.append(DatTable(
            name=name, set_name=set_name, step=self.step, increment=self.increment, mode=self.mode, time=time,
            total=_one_row(name), id_columns=id_names, columns=val_names,
            ids=a[:, :n_ids].astype(np.int64), values=a[:, n_ids:], header=header.strip(),
        ))

    @staticmethod
    def _leading_ids(line: str, n_ids: int) -> list[float] | None:
        """The ids of a damaged row, when its first ``n_ids`` blank-separated fields are whole numbers."""
        fields = line.split()[:n_ids]
        return [float(f) for f in fields] if len(fields) == n_ids and all(f.isdigit() for f in fields) else None

    @staticmethod
    def _column_names(name: str, names: list[str], sub: list[str],
                      rows: list[list[float]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Id and value column names. What is an id follows from the kind of table and its header, never from how the
        numbers look; the rows only decide the number of columns where the header does not name them."""
        usual = max(sorted({len(r) for r in rows}, reverse=True), key=[len(r) for r in rows].count)
        if _one_row(name):
            ids: tuple[str, ...] = ()
        elif name in KNOWN_COLUMNS:
            n = max(usual - len(KNOWN_COLUMNS[name]), 0)
            ids = tuple(sub[:n]) if len(sub) >= n else tuple(f"id{k}" for k in range(n))
        else:
            n = 0
            while n < len(names) and names[n] in ID_NAMES:
                n += 1
            ids = tuple(p.strip() for k in names[:n] for p in k.split("+"))
            names = names[n:]
            first = [r[0] for r in rows if r[0] == r[0]]
            if not ids and first and _whole(first):
                ids = ("node",)
        if any(len(r) == len(ids) + len(names) for r in rows) and names:
            return ids, tuple(names)
        n_vals = max(usual - len(ids), 0)
        if name in KNOWN_COLUMNS and len(KNOWN_COLUMNS[name]) == n_vals:
            return ids, KNOWN_COLUMNS[name]
        if n_vals == 1:
            return ids, ("value",)
        return ids, tuple(f"v{k}" for k in range(n_vals))

    def _statistics(self, m: re.Match) -> None:
        set_name, time = self._set_name(m), _float(m.group("time"))
        lines = self.lines
        while True:
            j = self.i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines):
                self.i = j
                return
            head = lines[j].strip()
            key = next((k for k in SECTION_TABLES if head.startswith(k)), None)
            if key is None:
                return
            self.i = j + 1
            rows = self._rows()
            tname, cols = SECTION_TABLES[key]
            if not rows or rows[0][1] is None:
                self.out.warnings.append(f"line {self.i}: table {tname!r} for set {set_name} has no readable row")
                continue
            vals = np.array(rows[0][1], np.float64)
            if vals.size != len(cols):
                cols = tuple(f"v{k}" for k in range(vals.size))
            self.out.tables.append(DatTable(
                name=tname, set_name=set_name, step=self.step, increment=self.increment, mode=self.mode,
                time=time, total=True, id_columns=(), columns=cols, ids=np.zeros((1, 0), np.int64),
                values=vals.reshape(1, -1), header=head,
            ))


def ip_stress(table: DatTable, mesh: Mesh) -> np.ndarray:
    """Contract ``stress_ip`` (n_tets, 4, 6) from an ``*EL PRINT`` S table of C3D10 elements.

    Points follow ``fea.fem.shape.tet_rule(4)``, components ``STRESS_COMPONENTS``. Elements the table does not
    cover are NaN. Element id k is mesh tetrahedron k - 1.
    """
    if table.columns != ("sxx", "syy", "szz", "sxy", "sxz", "syz") or table.ids.shape[1] != 2:
        raise SolverError(f"table {table.name!r} is not an *EL PRINT stress table", code="dat_layout",
                          details={"columns": list(table.columns)})
    elem = table.ids[:, 0] - 1
    point = table.ids[:, 1] - 1
    n_ip = len(CCX_C3D10_IP_ORDER)
    if point.min() < 0 or point.max() >= n_ip:
        raise NotSupportedError(f"stress table with integration points 1..{point.max() + 1}; only the 4-point C3D10 "
                                "rule is mapped")
    if elem.min() < 0 or elem.max() >= mesh.n_tets:
        raise SolverError("the stress table names elements that are not in the mesh", code="dat_mesh_mismatch")
    out = np.full((mesh.n_tets, n_ip, 6), np.nan)
    out[elem, np.asarray(CCX_C3D10_IP_ORDER)[point]] = table.values[:, DAT_STRESS_TO_CONTRACT]
    return out


# ------------------------------------------------------------------------------------------- MultiSolver JSON
#: Table names the .dat file uses for each print variable, so JSON and .dat tables can be found alike.
JSON_FIELD_NAMES = {"U": "displacements", "RF": "forces", "NT": "temperatures", "RFL": "heat generation",
                    "S": "stresses", "E": "strains"}
#: MultiSolver 0.2 labels the element stress columns sxx syy szz sxy syz szx, but the values are in the .dat
#: order sxx syy szz sxy sxz syz (shown with a pure-shear deck, tests/ccx/test_dat_ccx.py).
JSON_STRESS_MISLABEL = ["sxx", "syy", "szz", "sxy", "syz", "szx"]


def read_ccx_json(path: str | Path) -> DatData:
    """Read the ``<job>.json`` the MultiSolver build writes with ``CCX_JSON=1`` into the ``DatData`` layout.

    It holds the ``*NODE PRINT`` sets with 11 significant digits and their totals, eigenvalues (no
    participation factors), buckling factors, and for ``*EL PRINT`` S one stress per element (integration
    point 1 only). Set names lose the N/E suffix CalculiX adds internally. ``meta`` goes to ``DatData.meta``.
    """
    path = Path(path)
    if not path.is_file():
        raise SolverError(f"the JSON result file {path} does not exist", code="json_missing",
                          hint="only the MultiSolver build writes it, and only with CCX_JSON=1")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SolverError(f"the JSON result file {path} is not valid JSON: {exc}", code="json_parse_error",
                          hint="the run may have stopped while writing it") from None
    out = DatData(path=str(path))
    out.meta = doc.get("meta", {})
    for st in doc.get("steps", []):
        step = int(st.get("step_number", 0))
        if "modes" in st:
            modes = st["modes"]
            col = {k: np.array([m.get(k, np.nan) for m in modes], np.float64)
                   for k in ("eigenvalue", "frequency_rad_s", "frequency_hz")}
            dm = DatModes(step=step, mode=np.array([m["mode_number"] for m in modes], np.int64),
                          eigenvalue=col["eigenvalue"], omega=col["frequency_rad_s"], frequency=col["frequency_hz"],
                          omega_imag=np.zeros(len(modes)))
            if "total_effective_mass" in st:
                dm.total_effective_mass = np.array([st["total_effective_mass"][k] for k in _JSON_DIRS], np.float64)
            if "fraction_of_totals" in st:
                dm.mass_fraction = np.array([st["fraction_of_totals"][k] for k in _JSON_DIRS], np.float64)
            out.modes.append(dm)
        if "buckling_modes" in st:
            bm = st["buckling_modes"]
            out.buckling.append(DatBuckling(step=step, mode=np.array([b["mode_number"] for b in bm], np.int64),
                                            factor=np.array([b["buckling_factor"] for b in bm], np.float64)))
        for inc in st.get("increments", []):
            _json_increment(out, step, inc)
    return out


_JSON_DIRS = ("x", "y", "z", "rx", "ry", "rz")


def _json_set(name: str) -> str:
    return name[:-1] if name[-1:] in ("N", "E") else name


def _json_increment(out: DatData, step: int, inc: dict) -> None:
    number = int(inc.get("increment_number", 1))
    time = float(inc.get("step_time", np.nan))  # total_time is written as 0.0 by MultiSolver 0.2
    for entry in inc.get("node_sets", {}).values():
        field_code = entry.get("field", "")
        name = JSON_FIELD_NAMES.get(field_code, field_code)
        cols = tuple(entry.get("components", ()))
        vals = np.array(entry.get("values", []), np.float64).reshape(len(entry.get("nodes", [])), -1)
        set_name = _json_set(entry.get("set", ""))
        out.tables.append(DatTable(
            name=name, set_name=set_name, step=step, increment=number, mode=None, time=time, total=False,
            id_columns=("node",), columns=cols or tuple(f"v{k}" for k in range(vals.shape[1])),
            ids=np.array(entry.get("nodes", []), np.int64).reshape(-1, 1), values=vals, header=f"json {field_code}",
        ))
        if entry.get("total") is not None:
            total = np.array(entry["total"], np.float64).reshape(1, -1)
            tname = {"forces": "total force", "heat generation": "total heat generation"}.get(name, f"total {name}")
            out.tables.append(DatTable(
                name=tname, set_name=set_name, step=step, increment=number, mode=None, time=time, total=True,
                id_columns=(), columns=cols or tuple(f"v{k}" for k in range(total.shape[1])),
                ids=np.zeros((1, 0), np.int64), values=total, header=f"json {field_code} total",
            ))
    for entry in inc.get("element_sets", {}).values():
        field_code = entry.get("field", "")
        rows = entry.get("values", [])
        key = next((k for k in (rows[0] if rows else {}) if k != "element"), None)
        if key is None:
            continue
        cols = list(entry.get("components", ()))
        if field_code == "S" and cols == JSON_STRESS_MISLABEL:
            cols = ["sxx", "syy", "szz", "sxy", "sxz", "syz"]
        vals = np.array([r[key] for r in rows], np.float64).reshape(len(rows), -1)
        ids = np.array([[r["element"], 1] for r in rows], np.int64).reshape(-1, 2)
        out.tables.append(DatTable(
            name=JSON_FIELD_NAMES.get(field_code, field_code), set_name=_json_set(entry.get("set", "")), step=step,
            increment=number, mode=None, time=time, total=False, id_columns=("elem", "integ.pnt."),
            columns=tuple(cols) or tuple(f"v{k}" for k in range(vals.shape[1])), ids=ids, values=vals,
            header=f"json {field_code}",
        ))
