"""Read CalculiX ``.frd`` result files (ASCII or binary) into NumPy arrays, and map them to ``ResultStep``.

Format (cgx 2.24 manual, section 11, confirmed on files written by CalculiX 2.24):

* ``1C`` model name, ``1U`` user records, ``2C`` node block, ``3C`` element block, ``1P`` parameter records,
  ``100C`` nodal result block (then one ``-4`` and several ``-5`` records), `` 9999`` end of file.
* ASCII data lines are fixed width: `` -1``, the node id (I5 short format, I10 long format), then up to six
  ``E12.5`` values; a node with more values continues on `` -2`` lines. A block ends with `` -3``.
  Fields are read by column, never split on blanks, so ``1.00000E+00-2.50000E-03`` is two values.
* Binary blocks (``*NODE OUTPUT`` / ``*ELEMENT OUTPUT``; FORMAT 2 or 3 in the header) hold packed
  little-endian records: ``int32`` node id then float32 (2) or float64 (3) values; no `` -3`` line.
  CalculiX 2.24 writes coordinates as float64, elements as int32 and results as float32.
* A ``-5`` entity with IEXIST = 1 (``ALL``) is computed by the viewer and has no data column.

Result block headers give the step (``1PSTEP``: output counter, increment, step), the analysis type
(ICTYPE: 0 static, 1 time step, 2 frequency, 4 buckling in CalculiX 2.24), the value (time, frequency in Hz,
or buckling factor) and, for ``*FREQUENCY``, ``1PMODE`` and the generalised mass ``1PGM``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.core.mesh import Mesh
from fea.core.results import ResultStep

log = logging.getLogger(__name__)

#: Nodes per element for each frd element type (cgx manual, "Element Types").
FRD_ELEMENT_NODES = {1: 8, 2: 6, 3: 4, 4: 20, 5: 15, 6: 10, 7: 3, 8: 6, 9: 4, 10: 8, 11: 2, 12: 3}
#: frd element type names.
FRD_ELEMENT_NAMES = {1: "he8", 2: "pe6", 3: "te4", 4: "he20", 5: "pe15", 6: "te10", 7: "tr3", 8: "tr6",
                     9: "qu4", 10: "qu8", 11: "be2", 12: "be3"}
#: ICTYPE of a result block header.
ICTYPE_NAMES = {0: "static", 1: "time step", 2: "frequency", 3: "load step", 4: "user named"}

#: frd block name -> results-contract node field.
FIELD_MAP = {
    "DISP": "displacement",
    "VELO": "velocity",  # dynamic steps only
    "STRESS": "stress",
    "TOSTRAIN": "strain",
    "FORC": "reaction_force",  # internal nodal force: see ``to_result_steps``
    "RFL": "reaction_heat",  # conducted nodal heat: see ``to_result_steps``
    "NDTEMP": "temperature",
    "FLUX": "heat_flux",
    "PE": "plastic_strain",  # CalculiX 2.24 names the PEEQ block "PE"
    "PEEQ": "plastic_strain",
    "ERROR": "ccx_stress_error_percent",  # STR(%), written with every nodal stress
}
#: Component of the ``CONTACT`` block -> node field. One block holds six fields, so it is not in ``FIELD_MAP``.
CONTACT_FIELDS = {
    "COPEN": "contact_opening",
    "CSLIP1": "contact_slip_1",
    "CSLIP2": "contact_slip_2",
    "CPRESS": "contact_pressure",
    "CSHEAR1": "contact_shear_1",
    "CSHEAR2": "contact_shear_2",
}
#: The contact fields that have no value where the block is all zero: CalculiX has no contact there then, so the
#: pressure and the shear stress are zero, while the opening and the slip are not known.
CONTACT_MOTIONS = ("contact_opening", "contact_slip_1", "contact_slip_2")
_NO_VALUE = "No value (NaN) away from the dependent side of a contact"
_NO_MOTION = f"{_NO_VALUE}, and where CalculiX has no contact at that moment"
_TANGENT = "the {} tangent direction CalculiX picks on the face, which it does not write out"
#: The node fields that only CalculiX returns: name -> (SI unit or "%", what the number is).
CCX_FIELDS = {
    "contact_opening": ("m", f"Distance between the two sides; negative where they overlap, which is the contact pressure over the contact stiffness. {_NO_MOTION}."),
    "contact_slip_1": ("m", f"Sliding of the two sides along {_TANGENT.format('first')}. {_NO_MOTION}."),
    "contact_slip_2": ("m", f"Sliding of the two sides along {_TANGENT.format('second')}. {_NO_MOTION}."),
    "contact_pressure": ("Pa", f"Contact pressure, positive where the sides press on each other and negative where a bonded contact is pulled. {_NO_VALUE}."),
    "contact_shear_1": ("Pa", f"Friction stress along {_TANGENT.format('first')}. {_NO_VALUE}."),
    "contact_shear_2": ("Pa", f"Friction stress along {_TANGENT.format('second')}. {_NO_VALUE}."),
    "ccx_stress_error_percent": ("%", "CalculiX's own estimate of the error of the stress at the node (its STR(%) output), a rule of thumb from how much the "
                                      "stress varies in the elements there. It is not the error band of this program and no check uses it."),
}
#: Multiply the shear components of TOSTRAIN by this to get tensor shear. CalculiX 2.24 writes tensor
#: shear (e_xy, not gamma_xy); verified with a pure-shear patch test (tests/ccx/test_frd_ccx.py).
TOSTRAIN_SHEAR_TO_TENSOR = 1.0

#: Coordinate check in ``to_result_steps``: |x_frd - x_mesh| <= COORD_RTOL*|x_mesh| + COORD_ATOL_REL*diagonal.
#: ASCII coordinates are E12.5, so their rounding error is at most 5e-6 relative.
COORD_RTOL = 1.0e-5
COORD_ATOL_REL = 1.0e-9

_VALUES_PER_LINE = 6  # data values on one ASCII result line
_FIELD = 12  # width of an E12.5 field
_P10 = 10.0 ** np.arange(23)  # exact powers of ten
_E12_DIGITS = np.array([1, 3, 4, 5, 6, 7, 10, 11])  # digit positions in " d.dddddE+dd"
_E12_WEIGHTS = 10.0 ** np.arange(5, -1, -1)
_CHUNK = 1 << 14  # rows per vectorised chunk (keeps temporaries in cache)
_NUM_RE = re.compile(
    rb"[+-]?\d\.#[A-Za-z]+\d*(?:[Ee][+-]?\d+)?"  # MSVC runtime: 1.#QNAN0E+00, -1.#IND00E+00, 1.#INF00E+00
    # ordinary numbers, glued or not: the digits of an exponent end where the next field ("2.5...") starts, and
    # Fortran drops the E of a three-digit exponent
    rb"|[+-]?(?:\d+\.\d*|\.\d+)(?:[EeDd][+-]?(?:\d{1,3}(?=\d\.)|\d+)|[+-]\d{3}(?![\d.]))?"
    rb"|[+-]?\d+(?:[EeDd][+-]?\d+)?"
    rb"|[+-]?(?:nan|NaN|NAN|inf|Inf|INF)[A-Za-z]*(?:\([A-Za-z0-9_]*\))?"  # nan, -nan(ind), inf, infinity
)
_BARE_EXPONENT_RE = re.compile(rb"(?<=[\d.])(?=[+-]\d{3}$)")

#: Nodal values given as an array, or as a function of the step they belong to.
StepValues = np.ndarray | Callable[[ResultStep], np.ndarray]


# ------------------------------------------------------------------------------------------- data model
@dataclass(eq=False)
class FrdElements:
    """Elements of one frd type, in file order."""

    frd_type: int
    ids: np.ndarray  # (m,) int64
    nodes: np.ndarray  # (m, k) int64 node ids, in the frd node order of that type
    groups: np.ndarray  # (m,) int32
    materials: np.ndarray  # (m,) int32


@dataclass(eq=False)
class FrdBlock:
    """One nodal result block (``100C``)."""

    name: str  # DISP, STRESS, TOSTRAIN, FORC, NDTEMP, FLUX, PE, ENER, ERROR, ...
    components: tuple[str, ...]  # names of the stored components, file order
    entity_types: tuple[int, ...]  # -5 ICTYPE per stored component: 1 scalar, 2 vector, 4 tensor, 12, 14
    entity_indices: tuple[tuple[int, int], ...]  # -5 (ICIND1, ICIND2) per stored component
    step: int  # *STEP number (third number of 1PSTEP)
    increment: int  # increment in that step (second number of 1PSTEP)
    output: int  # NUMSTP of the 100C record: CalculiX's running output counter
    value: float  # time, frequency [Hz] or buckling factor
    ictype: int  # 0 static, 1 time step, 2 frequency, 3 load step, 4 user named (buckling in ccx 2.24)
    analysis: str  # ANALYS text, e.g. "MODAL"
    text: str  # TEXT field
    mode: int | None  # 1PMODE, written for *FREQUENCY
    params: dict[str, str]  # the 1P records written before this block, keyword -> rest of the record
    irtype: int  # 1 nodal data, material independent
    node_ids: np.ndarray  # (k,) int64, file order
    values: np.ndarray  # (k, n_components) float64, row i belongs to node_ids[i]

    @property
    def n_nodes(self) -> int:
        return int(self.node_ids.shape[0])


@dataclass(eq=False)
class FrdData:
    """Everything one ``.frd`` file holds."""

    path: str
    model_name: str
    user: dict[str, str]  # 1U records, keyword -> value
    node_ids: np.ndarray  # (n,) int64
    coords: np.ndarray  # (n, 3) float64
    elements: list[FrdElements]
    blocks: list[FrdBlock]
    binary: bool  # at least one block was binary
    complete: bool  # the end record (9999) was read
    warnings: list[str] = field(default_factory=list)

    def find(self, name: str, *, step: int | None = None, increment: int | None = None,
             mode: int | None = None) -> list[FrdBlock]:
        """Blocks with this name, optionally filtered by step, increment or mode."""
        return [
            b for b in self.blocks
            if b.name == name and (step is None or b.step == step) and (increment is None or b.increment == increment)
            and (mode is None or b.mode == mode)
        ]

    def aligned(self, block: FrdBlock, fill: float = np.nan) -> np.ndarray:
        """The block's values aligned to ``self.node_ids`` (``fill`` where the block has no value)."""
        if np.array_equal(block.node_ids, self.node_ids):
            return block.values
        n = self.node_ids.shape[0]
        out = np.full((n, block.values.shape[1]), fill, dtype=np.float64)
        if n == 0:
            return out
        order = np.argsort(self.node_ids, kind="stable")
        pos = order[np.minimum(np.searchsorted(self.node_ids, block.node_ids, sorter=order), n - 1)]
        ok = self.node_ids[pos] == block.node_ids
        out[pos[ok]] = block.values[ok]
        return out


# ------------------------------------------------------------------------------------------- reading
def read_frd(path: str | Path, *, strict: bool = True, read_elements: bool = True) -> FrdData:
    """Read a CalculiX ``.frd`` file.

    ``strict`` raises ``SolverError`` when the file is truncated or has no end record; with
    ``strict=False`` the complete blocks read so far are returned and ``complete`` is False.
    """
    path = Path(path)
    if not path.is_file():
        raise SolverError(f"the result file {path} does not exist", code="frd_missing",
                          hint="check the CalculiX log: the run probably stopped before writing results")
    buf = path.read_bytes()
    return _Reader(buf, str(path), strict=strict, read_elements=read_elements).run()


def parse_frd_bytes(buf: bytes, *, strict: bool = True, name: str = "<bytes>") -> FrdData:
    """Parse the contents of an ``.frd`` file already in memory."""
    return _Reader(bytes(buf), name, strict=strict, read_elements=True).run()


class _Truncated(Exception):
    pass


class _Reader:
    def __init__(self, buf: bytes, name: str, *, strict: bool, read_elements: bool) -> None:
        self.buf = buf
        self.name = name
        self.strict = strict
        self.read_elements = read_elements
        self.pos = 0
        self.warnings: list[str] = []
        self.params: dict[str, str] = {}
        self.blocks: list[FrdBlock] = []
        self.node_ids = np.zeros(0, np.int64)
        self.coords = np.zeros((0, 3), np.float64)
        self.elements: list[FrdElements] = []
        self.user: dict[str, str] = {}
        self.model_name = ""
        self.binary = False
        self.complete = False

    # ----------------------------------------------------------------- driver
    def run(self) -> FrdData:
        if re.search(rb"\S", self.buf) is None:  # (no strip(): it would copy the whole file)
            raise SolverError(f"the result file {self.name} is empty", code="frd_empty",
                              hint="CalculiX wrote no results: check its log and the *NODE FILE requests")
        try:
            try:
                self._loop()
            except (SolverError, ValueError, IndexError) as exc:
                if self.pos > len(self.buf):  # the record that failed is the last line and has no end of line
                    raise _Truncated("inside its last record") from None
                if isinstance(exc, SolverError):
                    raise
                raise SolverError(f"cannot read a record of {self.name}: {exc}", code="frd_parse_error") from exc
        except _Truncated as exc:
            msg = f"the result file {self.name} is truncated ({exc})"
            if self.strict:
                raise SolverError(msg, code="frd_truncated",
                                  hint="the CalculiX run stopped while writing; read with strict=False for the "
                                       "complete blocks") from None
            self.warnings.append(msg)
        if not self.complete:
            if self.strict:
                raise SolverError(f"the result file {self.name} has no end record (9999)", code="frd_incomplete",
                                  hint="the CalculiX run did not finish; read with strict=False for partial results")
            self.warnings.append("no end record (9999): the run did not finish")
        for w in self.warnings:
            log.warning("%s: %s", self.name, w)
        return FrdData(
            path=self.name, model_name=self.model_name, user=self.user, node_ids=self.node_ids,
            coords=self.coords, elements=self.elements, blocks=self.blocks, binary=self.binary,
            complete=self.complete, warnings=self.warnings,
        )

    def _line(self) -> bytes:
        """The next line (without its end of line), advancing past it: past the end of the data for a last line
        that has no end of line, which is how ``run`` knows a record that was cut off."""
        buf, pos = self.buf, self.pos
        if pos >= len(buf):
            raise _Truncated("unexpected end of file")
        eol = buf.find(b"\n", pos)
        if eol < 0:
            eol = len(buf)
        self.pos = eol + 1
        return buf[pos:eol].rstrip(b"\r")

    def _loop(self) -> None:
        n = len(self.buf)
        while self.pos < n:
            line = self._line()
            s = line.lstrip()
            if not s:
                continue
            if s.startswith(b"9999"):
                self.complete = True
                break
            if s.startswith(b"100C"):
                self._result_block(line)
            elif s.startswith(b"1P"):
                self._param(s)
            elif s.startswith(b"1U"):
                text = s[2:].decode("latin-1")
                key, _, rest = text.partition(" ")
                self.user[key.strip()] = rest.strip()
            elif s.startswith(b"1C"):
                self.model_name = s[2:].decode("latin-1").strip()
            elif s.startswith(b"2C"):
                self._node_block(s)
            elif s.startswith(b"3C"):
                self._element_block(s)
            else:
                self.warnings.append(f"unknown record skipped: {s[:40]!r}")

    def _param(self, s: bytes) -> None:
        key, _, rest = s[2:].decode("latin-1").strip().partition(" ")
        self.params[key] = rest.strip()

    # ----------------------------------------------------------------- nodes
    def _node_block(self, s: bytes) -> None:
        numnod, fmt = _count_and_format(s)
        if fmt in (2, 3):
            self.binary = True
            ids, xyz = self._binary_records(numnod, 3, np.float32 if fmt == 2 else np.float64)
        else:
            ids, xyz = self._ascii_records(numnod, 3, 5 if fmt == 0 else 10, "node block")
        self.node_ids, self.coords = ids, xyz

    # ----------------------------------------------------------------- elements
    def _element_block(self, s: bytes) -> None:
        numel, fmt = _count_and_format(s)
        if fmt == 2:
            self.binary = True
            self._binary_elements(numel)
        elif fmt in (0, 1):
            self._ascii_elements(numel, 5 if fmt == 0 else 10)
        else:
            raise SolverError(f"unknown element block format {fmt} in {self.name}", code="frd_parse_error")

    def _binary_elements(self, numel: int) -> None:
        buf, pos = self.buf, self.pos
        out: dict[int, list] = {}
        if numel:
            if pos + 16 > len(buf):
                raise _Truncated("inside the element block")
            first_type = int(np.frombuffer(buf, "<i4", count=2, offset=pos)[1])
            nn = FRD_ELEMENT_NODES.get(first_type)
            if nn is None:
                raise NotSupportedError(f"frd element type {first_type} is unknown")
            rec = 4 + nn
            uniform = pos + numel * rec * 4 <= len(buf)
            if uniform:
                arr = np.frombuffer(buf, "<i4", count=numel * rec, offset=pos).reshape(numel, rec)
                uniform = bool((arr[:, 1] == first_type).all())
            if uniform:
                self.pos = pos + numel * rec * 4
                if self.read_elements:
                    self.elements.append(FrdElements(first_type, arr[:, 0].astype(np.int64),
                                                     arr[:, 4:].astype(np.int64), arr[:, 2].astype(np.int32),
                                                     arr[:, 3].astype(np.int32)))
                return
            for _ in range(numel):  # mixed element types: walk record by record
                if pos + 16 > len(buf):
                    raise _Truncated("inside the element block")
                head = np.frombuffer(buf, "<i4", count=4, offset=pos)
                nn = FRD_ELEMENT_NODES.get(int(head[1]))
                if nn is None:
                    raise NotSupportedError(f"frd element type {int(head[1])} is unknown")
                if pos + (4 + nn) * 4 > len(buf):
                    raise _Truncated("inside the element block")
                nodes = np.frombuffer(buf, "<i4", count=nn, offset=pos + 16)
                out.setdefault(int(head[1]), []).append((int(head[0]), int(head[2]), int(head[3]), nodes))
                pos += (4 + nn) * 4
            self.pos = pos
        if self.read_elements:
            self._store_elements(out)

    def _ascii_elements(self, numel: int, w: int) -> None:
        buf = self.buf
        end = buf.find(b"\n -3", self.pos - 1)
        if end < 0:
            raise _Truncated("element block has no end record")
        start = self.pos
        self.pos = end + 1
        self._line()  # the -3 line
        if not self.read_elements or numel == 0 or end < start:
            return
        per_line = 15 if w == 5 else 10
        if self._ascii_elements_fast(start, end + 1, numel, w, per_line):
            return
        out: dict[int, list] = {}
        current: list | None = None
        for raw in buf[start:end + 1].split(b"\n"):
            line = raw.rstrip(b"\r")
            key = line[:3].strip()
            if key == b"-1":
                f = _fixed_ints(line[3:], [w, 5, 5, 5])
                current = [f[0], f[1], f[2], f[3], []]
                out.setdefault(f[1], []).append(current)
            elif key == b"-2" and current is not None:
                body = line[3:]
                current[4].extend(int(body[i:i + w]) for i in range(0, len(body) - w + 1, w) if body[i:i + w].strip())
        self._store_elements({t: [(e[0], e[2], e[3], np.asarray(e[4], np.int64)) for e in v] for t, v in out.items()})

    def _ascii_elements_fast(self, start: int, stop: int, numel: int, w: int, per_line: int) -> bool:
        buf = self.buf
        first_eol = buf.find(b"\n", start)
        head = buf[start:first_eol].rstrip(b"\r")
        try:
            etype = _fixed_ints(head[3:], [w, 5])[1]
        except ValueError:
            return False
        nn = FRD_ELEMENT_NODES.get(etype)
        if nn is None:
            return False
        n_lines = 1 + math.ceil(nn / per_line)
        eols, p = [], start
        for _ in range(n_lines):
            p = buf.find(b"\n", p)
            if p < 0 or p >= stop:
                return False
            eols.append(p - start)
            p += 1
        rec = eols[-1] + 1
        if (stop - start) != rec * numel:
            return False
        a = np.frombuffer(buf, np.uint8, count=stop - start, offset=start).reshape(numel, rec)
        if not ((a[:, eols] == 10).all() and (a[:, 1] == ord("-")).all() and (a[:, 2] == ord("1")).all()):
            return False
        ids = _ints(a[:, 3:3 + w])
        types = _ints(a[:, 3 + w:8 + w])
        if not (types == etype).all():
            return False
        groups = _ints(a[:, 8 + w:13 + w]).astype(np.int32)
        mats = _ints(a[:, 13 + w:18 + w]).astype(np.int32)
        cols = []
        line_starts = [0] + [e + 1 for e in eols[:-1]]
        left = nn
        for ls in line_starts[1:]:
            k = min(per_line, left)
            cols.append(_ints(a[:, ls + 3:ls + 3 + k * w], w))
            left -= k
        self.elements.append(FrdElements(etype, ids, np.hstack(cols), groups, mats))
        return True

    def _store_elements(self, out: dict[int, list]) -> None:
        for etype, rows in out.items():
            ids = np.array([r[0] for r in rows], np.int64)
            groups = np.array([r[1] for r in rows], np.int32)
            mats = np.array([r[2] for r in rows], np.int32)
            nodes = np.vstack([np.asarray(r[3], np.int64) for r in rows]) if rows else np.zeros((0, 0), np.int64)
            self.elements.append(FrdElements(etype, ids, nodes, groups, mats))

    # ----------------------------------------------------------------- results
    def _result_block(self, line: bytes) -> None:
        h = _parse_100c(line)
        line4 = self._line()
        if line4.lstrip()[:2] != b"-4":
            raise SolverError(f"result block without its -4 record in {self.name}: {line4[:40]!r}",
                              code="frd_parse_error")
        name, ncomps, irtype = _parse_m4(line4)
        comps, etypes, eidx = [], [], []
        n5 = 0
        binary = h["format"] in (2, 3)
        while not binary or n5 < ncomps:  # binary data follows the last -5 record at once and may look like one
            save = self.pos
            nxt = self._line()
            key = nxt.lstrip()[:2]
            if key == b"-5":
                n5 += 1
                cname, ctype, i1, i2, iexist = _parse_m5(nxt)
                if iexist != 1:  # IEXIST = 1: computed by the viewer, no data column
                    comps.append(cname)
                    etypes.append(ctype)
                    eidx.append((i1, i2))
            elif key == b"-6":
                continue
            else:
                self.pos = save
                break
        if binary and n5 != ncomps:
            raise SolverError(f"block {name} of {self.name}: {ncomps} component records announced, {n5} found before "
                              "the binary data", code="frd_parse_error")
        if irtype != 1:
            raise NotSupportedError(f"frd block {name} holds material-dependent data (IRTYPE={irtype})",
                                    hint="CalculiX 2.24 does not write this layout")
        nval = len(comps)
        fmt = h["format"]
        if fmt in (2, 3):
            self.binary = True
            ids, vals = self._binary_records(h["numnod"], nval, np.float32 if fmt == 2 else np.float64)
        else:
            ids, vals = self._ascii_records(h["numnod"], nval, 5 if fmt == 0 else 10, f"block {name}")
        params = dict(self.params)
        self.params = {}
        step_tokens = params.get("STEP", "").split()
        mode_tok = params.get("MODE", "").split()
        block = FrdBlock(
            name=name, components=tuple(comps), entity_types=tuple(etypes), entity_indices=tuple(eidx),
            step=int(step_tokens[2]) if len(step_tokens) >= 3 else 1,
            increment=int(step_tokens[1]) if len(step_tokens) >= 2 else 1,
            output=h["numstp"], value=h["value"], ictype=h["ictype"], analysis=h["analysis"], text=h["text"],
            mode=int(mode_tok[0]) if mode_tok else None, params=params, irtype=irtype,
            node_ids=ids, values=vals,
        )
        if ncomps != n5:
            self.warnings.append(f"block {name}: header says {ncomps} components, found {n5} -5 records")
        self.blocks.append(block)

    def _binary_records(self, count: int, nval: int, ftype) -> tuple[np.ndarray, np.ndarray]:
        rec = np.dtype([("id", "<i4"), ("v", np.dtype(ftype).newbyteorder("<"), (nval,))])
        stop = self.pos + count * rec.itemsize
        if stop > len(self.buf):
            raise _Truncated(f"a binary block needs {count * rec.itemsize} bytes")
        data = np.frombuffer(self.buf, rec, count=count, offset=self.pos)
        self.pos = stop
        return data["id"].astype(np.int64), data["v"].astype(np.float64).reshape(count, nval)

    def _ascii_records(self, count: int, nval: int, w: int, what: str) -> tuple[np.ndarray, np.ndarray]:
        buf = self.buf
        end = buf.find(b"\n -3", self.pos - 1)
        if end < 0:
            raise _Truncated(f"{what} has no end record (-3)")
        start = self.pos
        self.pos = end + 1
        self._line()  # the -3 line
        if end < start:  # empty block
            if count:
                msg = f"{what}: header says {count} nodes, the block is empty"
                if self.strict:
                    raise SolverError(f"{msg} ({self.name})", code="frd_parse_error",
                                      hint="read with strict=False for the other blocks")
                self.warnings.append(msg)
            return np.zeros(0, np.int64), np.zeros((0, nval), np.float64)
        ids, vals = _parse_ascii_data(buf, start, end + 1, nval, w, what)
        if ids.shape[0] != count:
            self.warnings.append(f"{what}: header says {count} nodes, read {ids.shape[0]}")
        return ids, vals


# ------------------------------------------------------------------------------------------- record parsing
def _count_and_format(s: bytes) -> tuple[int, int]:
    """NUMNOD/NUMELEM and FORMAT of a 2C or 3C record."""
    tok = s[2:].split()
    if not tok:
        raise SolverError(f"bad block header {s[:60]!r}", code="frd_parse_error")
    count = int(tok[0])
    fmt = int(tok[-1]) if len(tok) >= 2 else 1
    return count, fmt


def _parse_100c(line: bytes) -> dict[str, Any]:
    """Fields of a 100C record: (1X,' 100','C',6A1,E12.5,I12,20A1,I2,I5,10A1,I2)."""
    text = line.decode("latin-1")
    i = text.index("100C") + 4  # SETNAME starts right after the code
    try:
        out = {
            "setname": text[i:i + 6].strip(),
            "value": float(text[i + 6:i + 18]),
            "numnod": int(text[i + 18:i + 30]),
            "text": text[i + 30:i + 50].strip(),
            "ictype": int(text[i + 50:i + 52]),
            "numstp": int(text[i + 52:i + 57]),
            "analysis": text[i + 57:i + 67].strip(),
            "format": int(text[i + 67:i + 69] or "0"),
        }
    except ValueError:
        raise SolverError(f"cannot read the result block header {text!r}", code="frd_parse_error") from None
    return out


def _parse_m4(line: bytes) -> tuple[str, int, int]:
    """Fields of a -4 record: (1X,I2,2X,8A1,2I5)."""
    text = line.decode("latin-1")
    try:
        return text[5:13].strip(), int(text[13:18]), int(text[18:23] or "1")
    except ValueError:
        tok = text.split()
        return tok[1], int(tok[2]), int(tok[3]) if len(tok) > 3 else 1


def _parse_m5(line: bytes) -> tuple[str, int, int, int, int]:
    """Name, ICTYPE, ICIND1, ICIND2 and IEXIST of a -5 record: (1X,I2,2X,8A1,5I5,8A1)."""
    text = line.decode("latin-1")

    def num(a: int, b: int) -> int:
        f = text[a:b].strip()
        return int(f) if f else 0

    try:
        return text[5:13].strip(), num(18, 23), num(23, 28), num(28, 33), num(33, 38)
    except ValueError:
        tok = text.split()
        vals = [int(t) for t in tok[2:7] if t.lstrip("-").isdigit()] + [0] * 5
        return tok[1], vals[1], vals[2], vals[3], vals[4]


def _fixed_ints(body: bytes, widths: list[int]) -> list[int]:
    out, p = [], 0
    for w in widths:
        out.append(int(body[p:p + w]))
        p += w
    return out


def _ints(chars: np.ndarray, width: int | None = None) -> np.ndarray:
    """(n, k*width) uint8 right-aligned integer fields -> (n, k) int64, or (n,) when k is 1 and width is None.

    Raises ValueError on a field that is not an integer.
    """
    n, total = chars.shape
    w = width or total
    k = total // w
    out = np.empty((n, k), np.int64)
    pw = 10 ** np.arange(w - 1, -1, -1, dtype=np.int64)
    rows = max(1, _CHUNK // k)
    for s in range(0, n, rows):
        c = np.ascontiguousarray(chars[s:s + rows]).reshape(-1, w)
        d = c - np.uint8(48)
        digit = d < 10
        # digits with blanks only to their left; signs or left-aligned fields take the general path
        if (digit | (c == 32)).all() and digit[:, -1].all() and not (digit[:, :-1] & ~digit[:, 1:]).any():
            out[s:s + rows] = (np.where(digit, d, 0).astype(np.int64) @ pw).reshape(-1, k)
        else:
            out[s:s + rows] = c.view(f"S{w}").reshape(-1).astype(np.int64).reshape(-1, k)
    return out[:, 0] if width is None and k == 1 else out


def _decode_e12(f: np.ndarray) -> np.ndarray:
    """(n, 12) uint8 ``E12.5`` fields -> float64, correctly rounded (identical to strtod).

    Fields that do not have the exact ``sd.dddddEsdd`` layout, or whose decimal exponent is outside the
    range where powers of ten are exact, go through the general conversion. Works in row chunks so the
    temporaries stay in cache.
    """
    n = f.shape[0]
    out = np.empty(n, np.float64)
    for s in range(0, n, _CHUNK):
        out[s:s + _CHUNK] = _decode_e12_chunk(f[s:s + _CHUNK])
    return out


def _decode_e12_chunk(c: np.ndarray) -> np.ndarray:
    d = c - np.uint8(48)
    dd = d[:, _E12_DIGITS]
    s0, s9 = c[:, 0], c[:, 9]
    ok = (dd < 10).all(axis=1) & (c[:, 2] == 46) & (c[:, 8] == 69) & ((s9 == 43) | (s9 == 45)) & ((s0 == 32) | (s0 == 45))
    m = dd[:, :6].astype(np.float64) @ _E12_WEIGHTS  # six mantissa digits: an exact integer
    e = dd[:, 6].astype(np.int32) * 10 + dd[:, 7]
    e = np.where(s9 == 45, -e, e) - 5
    ok &= (e >= -22) & (e <= 22)
    p = _P10[np.minimum(np.abs(e), 22)]
    v = np.where(e >= 0, m * p, m / p)  # one rounding of exact operands
    np.negative(v, out=v, where=s0 == 45)
    bad = np.flatnonzero(~ok)
    if bad.size:
        v[bad] = _slow_floats(c[bad])
    return v


def _slow_floats(f: np.ndarray) -> np.ndarray:
    """General conversion of fixed-width fields; text that is not a number becomes NaN."""
    s = np.ascontiguousarray(f).view(f"S{f.shape[1]}").reshape(-1)
    try:
        return s.astype(np.float64)
    except ValueError:
        return np.array([_token_float(t.strip()) for t in s.tolist()], np.float64)


def _token_float(tok: bytes) -> float:
    try:
        return float(_BARE_EXPONENT_RE.sub(b"e", tok.replace(b"D", b"E").replace(b"d", b"e")))
    except ValueError:
        low = tok.lower()
        if b"inf" in low and b"nan" not in low and b"ind" not in low:
            return -math.inf if low.startswith(b"-") else math.inf
        return math.nan


def _parse_ascii_data(buf: bytes, start: int, stop: int, nval: int, w: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Node ids and values of the ASCII data lines in ``buf[start:stop]`` (whole lines)."""
    nlines = math.ceil(nval / _VALUES_PER_LINE) if nval else 1
    fast = _ascii_fast(buf, start, stop, nval, w, nlines)
    if fast is not None:
        return fast
    if nlines == 1:
        return _ascii_mixed(buf, start, stop, nval, w, what)
    return _ascii_slow(buf[start:stop], nval, w, what)


def _record_shape(buf: bytes, start: int, stop: int, nlines: int) -> tuple[int, list[int]] | None:
    """Length of one record (``nlines`` lines) and the offsets of its end-of-line bytes."""
    eols, p = [], start
    for _ in range(nlines):
        p = buf.find(b"\n", p, stop)
        if p < 0:
            return None
        eols.append(p - start)
        p += 1
    return eols[-1] + 1, eols


def _ascii_fast(buf: bytes, start: int, stop: int, nval: int, w: int, nlines: int):
    """Vectorised read when every record has the same layout; None if it does not."""
    shape = _record_shape(buf, start, stop, nlines)
    if shape is None:
        return None
    rec, eols = shape
    total = stop - start
    if total % rec:
        return None
    n = total // rec
    a = np.frombuffer(buf, np.uint8, count=total, offset=start).reshape(n, rec)
    line_starts = [0] + [e + 1 for e in eols[:-1]]
    # layout check: every line ends where the first record's lines end and starts with -1 / -2
    if not (a[:, eols] == 10).all():
        return None
    if not ((a[:, 1] == ord("-")).all() and (a[:, 2] == ord("1")).all()):
        return None
    for ls in line_starts[1:]:
        if not ((a[:, ls + 1] == ord("-")).all() and (a[:, ls + 2] == ord("2")).all()):
            return None
    segs, left, col = [], nval, 0
    for ls, eol in zip(line_starts, eols, strict=True):
        k = min(_VALUES_PER_LINE, left)
        line_len = eol - ls - (1 if a[0, eol - 1] == 13 else 0)
        if line_len != 3 + w + k * _FIELD:  # not E12.5 fields: let the general path decide
            return None
        segs.append((ls + 3 + w, k, col))
        left -= k
        col += k
    try:
        ids = _ints(a[:, 3:3 + w])
    except ValueError:
        return None
    vals = np.empty((n, nval), np.float64)
    rows = max(1, _CHUNK // max(nval, 1))
    for s in range(0, n, rows):
        blk = a[s:s + rows]
        for o, k, c0 in segs:
            f = np.ascontiguousarray(blk[:, o:o + k * _FIELD]).reshape(-1, _FIELD)
            vals[s:s + rows, c0:c0 + k] = _decode_e12_chunk(f).reshape(-1, k)
    return ids, vals


def _ascii_mixed(buf: bytes, start: int, stop: int, nval: int, w: int, what: str):
    """One-line records where some lines break the fixed layout (e.g. a 13-character field)."""
    a = np.frombuffer(buf, np.uint8, count=stop - start, offset=start)
    nl = np.flatnonzero(a == 10)
    if nl.size == 0 or nl[-1] != a.size - 1:
        return _ascii_slow(buf[start:stop], nval, w, what)
    starts = np.concatenate(([0], nl[:-1] + 1))
    lens = nl - starts
    lens = lens - (a[np.maximum(nl - 1, 0)] == 13)
    want = 3 + w + nval * _FIELD
    good = (lens == want) & (a[starts + 1] == ord("-")) & (a[starts + 2] == ord("1"))
    ids = np.empty(starts.size, np.int64)
    vals = np.empty((starts.size, nval), np.float64)
    # runs of good lines with equal stride are parsed as 2-D views
    idx_good = np.flatnonzero(good)
    if idx_good.size:
        breaks = np.flatnonzero(np.diff(idx_good) != 1) + 1
        for run in np.split(idx_good, breaks):
            r0, r1 = int(run[0]), int(run[-1]) + 1
            s0 = int(starts[r0])
            stride = int(nl[r0] - starts[r0] + 1)
            if s0 + stride * (r1 - r0) != int(nl[r1 - 1]) + 1:  # CR/LF mix inside the run
                for r in range(r0, r1):
                    good[r] = False
                continue
            v = a[s0:s0 + stride * (r1 - r0)].reshape(r1 - r0, stride)
            ids[r0:r1] = _ints(v[:, 3:3 + w])
            vals[r0:r1] = _decode_e12(np.ascontiguousarray(v[:, 3 + w:3 + w + nval * _FIELD]).reshape(-1, _FIELD)
                                      ).reshape(r1 - r0, nval)
    for r in np.flatnonzero(~good):
        line = bytes(a[starts[r]:nl[r]]).rstrip(b"\r")
        i, v = _slow_line(line, nval, w, what)
        ids[r] = i
        vals[r] = v
    return ids, vals


def _slow_line(line: bytes, nval: int, w: int, what: str) -> tuple[int, list[float]]:
    if line[:3].strip() != b"-1":
        raise SolverError(f"{what}: unexpected line {line[:60]!r}", code="frd_parse_error")
    try:
        node = int(line[3:3 + w])
        rest = line[3 + w:]
    except ValueError:
        tok = _NUM_RE.findall(line[3:])
        node, rest = int(tok[0]), b" ".join(tok[1:])
    vals = [_token_float(t) for t in _NUM_RE.findall(rest)]
    if len(vals) != nval:
        raise SolverError(f"{what}: expected {nval} values, found {len(vals)} in {line[:100]!r}",
                          code="frd_parse_error")
    return node, vals


def _ascii_slow(body: bytes, nval: int, w: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Line-by-line read with a number tokenizer; handles any spacing, glued fields and continuation lines."""
    ids: list[int] = []
    rows: list[list[float]] = []
    for raw in body.split(b"\n"):
        line = raw.rstrip(b"\r")
        if not line.strip():
            continue
        key = line[:3].strip()
        if key == b"-1":
            try:
                node = int(line[3:3 + w])
                rest = line[3 + w:]
            except ValueError:
                tok = _NUM_RE.findall(line[3:])
                node, rest = int(tok[0]), b" ".join(tok[1:])
            ids.append(node)
            rows.append([_token_float(t) for t in _NUM_RE.findall(rest)])
        elif key == b"-2" and rows:
            rows[-1].extend(_token_float(t) for t in _NUM_RE.findall(line[3 + w:] if len(line) > 3 + w else b""))
        else:
            raise SolverError(f"{what}: unexpected line {line[:60]!r}", code="frd_parse_error")
    bad = [i for i, r in enumerate(rows) if len(r) != nval]
    if bad:
        raise SolverError(f"{what}: node {ids[bad[0]]} has {len(rows[bad[0]])} values, expected {nval}",
                          code="frd_parse_error")
    return np.asarray(ids, np.int64), np.asarray(rows, np.float64).reshape(len(ids), nval)


# ------------------------------------------------------------------------------------------- results contract
_VECTOR_INDEX = {1: 0, 2: 1, 3: 2}
_TENSOR_INDEX = {(1, 1): 0, (2, 2): 1, (3, 3): 2, (1, 2): 3, (2, 1): 3, (2, 3): 4, (3, 2): 4, (3, 1): 5, (1, 3): 5}
_STATIC_KINDS = ("static", "thermal", "increment", "time")
_ALL_KINDS = ("auto", "static", "mode", "buckling_mode", "increment", "time", "thermal")
_THERMAL_ONLY = {"NDTEMP", "FLUX", "RFL", "HFL", "HERROR"}


def _component_order(block: FrdBlock, width: int) -> np.ndarray:
    """Column of ``block.values`` for each contract component (xyz or STRESS_COMPONENTS order)."""
    order = np.full(width, -1, np.int64)
    unknown = []  # columns whose -5 record names no component
    for col, (etype, (i1, i2)) in enumerate(zip(block.entity_types, block.entity_indices, strict=True)):
        slot = None
        if width == 3 and etype == 2:
            slot = _VECTOR_INDEX.get(i1)
        elif width == 6 and etype == 4:
            slot = _TENSOR_INDEX.get((i1, i2))
        if slot is None:
            unknown.append(col)
        elif order[slot] < 0:
            order[slot] = col
        else:
            raise SolverError(f"frd block {block.name} names the same component twice", code="frd_layout",
                              details={"components": list(block.components)})
    missing = np.flatnonzero(order < 0)
    if missing.size == width and len(unknown) == width:
        return np.arange(width)  # the -5 records carry no indices at all: the file order
    if missing.size == 1 and len(unknown) == 1:
        order[missing[0]] = unknown[0]  # one left on each side
    elif missing.size:
        raise SolverError(f"frd block {block.name} does not hold {width} components in a known layout",
                          code="frd_layout", details={"components": list(block.components)})
    return order


def _merge_blocks(first: FrdBlock, second: FrdBlock) -> FrdBlock:
    """One block with the nodes of two blocks of the same output event; the second wins where both have a node."""
    if first.values.shape[1] != second.values.shape[1] or first.entity_indices != second.entity_indices:
        raise SolverError(f"two {second.name} blocks of one output event have different components", code="frd_layout",
                          details={"first": list(first.components), "second": list(second.components)})
    again = np.isin(first.node_ids, second.node_ids)
    if again.any():
        order = np.argsort(second.node_ids, kind="stable")
        at = order[np.searchsorted(second.node_ids, first.node_ids[again], sorter=order)]
        a, b = first.values[again], second.values[at]
        differ = int((np.abs(a - b) > 1e-5 * np.maximum(np.abs(a), np.abs(b))).any(axis=1).sum())
        if differ:
            log.warning("step %d increment %d: two %s blocks differ at %d node(s); the second is used there",
                        second.step, second.increment, second.name, differ)
    return replace(second, node_ids=np.concatenate([first.node_ids[~again], second.node_ids]),
                   values=np.concatenate([first.values[~again], second.values]))


def _field_array(block: FrdBlock, fname: str, n_nodes: int) -> np.ndarray:
    """One contract field on all mesh nodes from one frd block (node k in the file is mesh node k - 1)."""
    width = {"displacement": 3, "velocity": 3, "reaction_force": 3, "heat_flux": 3, "stress": 6, "strain": 6}.get(fname, 1)
    if width == 1:
        if block.values.shape[1] < 1:
            raise SolverError(f"frd block {block.name} has no data column", code="frd_layout")
        vals = block.values[:, :1]
    else:
        vals = block.values[:, _component_order(block, width)]
    if fname == "strain" and TOSTRAIN_SHEAR_TO_TENSOR != 1.0:
        vals = vals.copy()
        vals[:, 3:] *= TOSTRAIN_SHEAR_TO_TENSOR
    sparse = fname in ("reaction_force", "reaction_heat")  # no value at a node means nothing is held there
    fill = 0.0 if sparse else np.nan
    idx = block.node_ids - 1
    inside = (idx >= 0) & (idx < n_nodes)
    if inside.all() and idx.shape[0] == n_nodes and (idx == np.arange(n_nodes)).all():
        out = np.ascontiguousarray(vals, dtype=np.float64)
    else:
        out = np.full((n_nodes, width), fill, np.float64)
        out[idx[inside]] = vals[inside]
        missing = n_nodes - int(np.unique(idx[inside]).size)
        if missing and not sparse:
            log.warning("frd block %s has no value at %d of %d mesh nodes (set to NaN)", block.name, missing, n_nodes)
    return out[:, 0].copy() if width == 1 else out


def _contact_arrays(block: FrdBlock, nodes: np.ndarray) -> dict[str, np.ndarray]:
    """The node fields of a ``CONTACT`` block; NaN at every node that is not in the boolean mask ``nodes``.

    CalculiX writes the block for every node of the mesh, with zeros where there is nothing to say, so the file does
    not tell a node away from a contact from one without pressure: the caller has to name the nodes.
    """
    idx = block.node_ids - 1
    inside = (idx >= 0) & (idx < nodes.size)
    inside[inside] = nodes[idx[inside]]
    touching = (block.values[inside] != 0.0).any(axis=1)
    out: dict[str, np.ndarray] = {}
    for col, component in enumerate(block.components):
        name = CONTACT_FIELDS.get(component)
        if name is None:
            log.warning("frd block %s has a component %s that is not known here; it is left out", block.name, component)
            continue
        values = block.values[inside, col]
        out[name] = np.full(nodes.size, np.nan)
        out[name][idx[inside]] = np.where(touching, values, np.nan) if name in CONTACT_MOTIONS else values
    return out


def _check_nodes(frd: FrdData, mesh: Mesh, rtol: float, atol_rel: float) -> None:
    ids = frd.node_ids
    if ids.size == 0:
        raise SolverError("the result file has no node block", code="frd_no_nodes")
    idx = ids - 1
    inside = (idx >= 0) & (idx < mesh.n_nodes)
    if not inside.all():
        extra = int((~inside).sum())
        log.info("%d node(s) in the result file are not mesh nodes (ids above %d); they are ignored",
                 extra, mesh.n_nodes)
    if inside.sum() == 0:
        raise SolverError("no node of the result file is a mesh node", code="frd_mesh_mismatch")
    x_mesh = mesh.nodes[idx[inside]]
    x_frd = frd.coords[inside]
    lo, hi = mesh.bbox()
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    err = np.abs(x_frd - x_mesh)
    tol = rtol * np.abs(x_mesh) + atol_rel * diag
    if not (err <= tol).all():
        worst = int(np.argmax((err - tol).max(axis=1)))
        node = int(ids[inside][worst])
        raise SolverError(
            f"node {node} of the result file is at {x_frd[worst].tolist()}, the mesh has {x_mesh[worst].tolist()}",
            code="frd_mesh_mismatch",
            hint="the result file does not belong to this mesh, or the deck was not written in metres",
            details={"node": node, "max_error_m": float(err.max())},
        )


def _group_blocks(frd: FrdData) -> list[list[FrdBlock]]:
    """Consecutive blocks written at the same output event."""
    groups: list[list[FrdBlock]] = []
    key = None
    for b in frd.blocks:
        k = (b.step, b.increment, b.output, b.ictype, b.value, b.mode)
        if k != key:
            groups.append([])
            key = k
        groups[-1].append(b)
    return groups


def _kinds(groups: list[list[FrdBlock]], kind: str) -> list[tuple[str, float, str]]:
    """(kind, value, label) for each group, from the block headers."""
    inc_per_step: dict[int, set[int]] = {}
    for g in groups:
        if g[0].ictype in (0, 3):
            inc_per_step.setdefault(g[0].step, set()).add(g[0].increment)
    n_buckle: dict[int, int] = {}  # buckling groups seen per step
    out = []
    for g in groups:
        b = g[0]
        if b.ictype == 2:
            mode = b.mode if b.mode is not None else b.output
            out.append(("mode", b.value, f"step {b.step} mode {mode}: {b.value:.6g} Hz"))
        elif b.ictype == 4:
            # CalculiX 2.24 writes the static state under the step's loads first (header value 0), then one group
            # per buckling mode. Its value is 1: a static step's value is the factor on the study's loads.
            seen = n_buckle.get(b.step, 0)
            n_buckle[b.step] = seen + 1
            if seen == 0 and b.value == 0.0:
                out.append(("static", 1.0, f"step {b.step}: base state of the buckling step"))
            else:
                n = sum(1 for x in out if x[0] == "buckling_mode" and x[2].startswith(f"step {b.step} ")) + 1
                out.append(("buckling_mode", b.value, f"step {b.step} buckling mode {n}: factor {b.value:.6g}"))
        elif b.ictype == 1:
            out.append(("time", b.value, f"step {b.step} increment {b.increment}: time {b.value:.6g}"))
        else:
            if kind in _STATIC_KINDS:
                k = kind
            elif len(inc_per_step.get(b.step, ())) > 1:
                k = "increment"
            elif {x.name for x in g} <= _THERMAL_ONLY and any(x.name == "NDTEMP" for x in g):
                k = "thermal"
            else:
                k = "static"
            label = f"step {b.step}" + (f" increment {b.increment}" if k == "increment" else "") + f": time {b.value:.6g}"
            out.append((k, b.value, label))
    return out


def to_result_steps(
    frd: FrdData,
    mesh: Mesh,
    *,
    kind: str = "auto",
    supported: np.ndarray | None = None,
    applied_force: StepValues | None = None,
    fixed_temperature: np.ndarray | None = None,
    applied_heat: StepValues | None = None,
    contact_nodes: np.ndarray | None = None,
    coord_rtol: float = COORD_RTOL,
    coord_atol_rel: float = COORD_ATOL_REL,
) -> list[ResultStep]:
    """Map frd blocks to ``ResultStep`` objects on ``mesh`` (frd node k is mesh node k - 1).

    Kind and value of each step come from the block headers: modes (frequency in Hz) from ``*FREQUENCY``,
    buckling modes (load factor) from ``*BUCKLE``, time points from dynamic and transient steps. The base state
    CalculiX writes first in a buckling step carries 0 in its header; it is the static state under the step's
    loads, so its value is 1, the load factor. ``kind`` sets the kind of static-like steps (``static``,
    ``thermal``, ``increment``, ``time``); ``mode`` or ``buckling_mode`` instead demands that the file holds such
    steps. ``auto`` infers it. Fields of a mode are scaled to unit generalised mass together, except the stress
    error estimate, which is a percentage.

    CalculiX writes ``FORC`` as the internal nodal force: the reaction plus the applied load at supported dofs and
    the applied load alone at free ones (a node can be both, e.g. supported in y and loaded in x). For the
    ``reaction_force`` of the results contract pass

    * ``supported``: boolean mask of constrained dofs, (n_nodes, 3), or of whole nodes, (n_nodes,). The force is
      zero elsewhere. Without it the field holds the internal force as it is, and a warning says so.
    * ``applied_force``: nodal loads in N, (n_nodes, 3), subtracted at the supported dofs. Needed as soon as a load
      touches a supported node: a pressure or gravity on an element at the support does.

    ``RFL`` is the same for heat: the conducted nodal heat, which is the heat a fixed temperature puts in plus the
    applied heat of that node. ``reaction_heat`` is written only when ``fixed_temperature`` is given (boolean mask
    (n_nodes,) or node indices), minus ``applied_heat`` (n_nodes,) in W there. CalculiX leaves the stored heat out
    of ``RFL``, so in a transient ``applied_heat`` must be a function that returns the applied heat minus
    ``C dT/dt`` (``_reactions.stored_heat``); without one a transient step gets no ``reaction_heat``.

    ``contact_nodes`` is the boolean mask (n_nodes,) of the nodes CalculiX reports contact results on: those of the
    dependent sides. The contact fields (``CONTACT_FIELDS``) are written only when it is given, with NaN, "no value",
    at every other node, because the file itself holds zeros there.

    ``applied_force`` and ``applied_heat`` may be functions of the step (kind, value and its other fields), for loads
    that follow a history or the temperature. Nothing is subtracted in modes. ``fea.ccx._reactions`` computes masks
    and loads from a study. Nodes absent from a reaction block are zero.

    The study runner (``fea.ccx.solve.run_ccx_study``) does not pass ``applied_force``: it owns the applied-load
    subtraction, because it has the 11-digit copies of the nodal force (JSON, ``.dat``) and, with large deformation,
    the pressure on the displaced faces. It asks this function for the masks only and passes a zero ``applied_heat``.
    ``applied_force=`` stays for other callers, who read a ``.frd`` file without the runner.
    """
    if kind not in _ALL_KINDS:
        raise InputError(f"unknown step kind {kind!r}", hint=f"use one of {', '.join(_ALL_KINDS)}")
    _check_nodes(frd, mesh, coord_rtol, coord_atol_rel)
    groups = _group_blocks(frd)
    kinds = _kinds(groups, kind)
    if kind in ("mode", "buckling_mode") and not any(k == kind for k, *_ in kinds):
        raise SolverError(f"the result file holds no {kind.replace('_', ' ')} blocks", code="frd_no_modes",
                          details={"blocks": sorted({b.name for b in frd.blocks})})
    held = None
    if fixed_temperature is not None:
        given = np.asarray(fixed_temperature)
        held = np.zeros(mesh.n_nodes, dtype=bool)
        if given.dtype == bool and given.shape != held.shape:
            raise InputError(f"fixed_temperature must have shape ({mesh.n_nodes},), not {given.shape}")
        held[given if given.dtype == bool else given.astype(np.int64)] = True
    support_mask = None
    if supported is not None:
        support_mask = np.asarray(supported, dtype=bool)
        if support_mask.shape not in ((mesh.n_nodes,), (mesh.n_nodes, 3)):
            raise InputError(f"supported must have shape ({mesh.n_nodes},) or ({mesh.n_nodes}, 3), "
                             f"not {support_mask.shape}")
        if support_mask.ndim == 1:
            support_mask = np.repeat(support_mask[:, None], 3, axis=1)
    touched = None
    if contact_nodes is not None:
        touched = np.asarray(contact_nodes)
        if touched.dtype != bool or touched.shape != (mesh.n_nodes,):
            raise InputError(f"contact_nodes must be a boolean mask of shape ({mesh.n_nodes},)")
    steps: list[ResultStep] = []
    for i, (g, (k, value, label)) in enumerate(zip(groups, kinds, strict=True)):
        blocks: dict[str, FrdBlock] = {}
        for b in g:
            fname = FIELD_MAP.get(b.name)
            if fname is None or b.n_nodes == 0:  # (an announced but empty block is reported by the reader)
                continue
            blocks[fname] = _merge_blocks(blocks[fname], b) if fname in blocks else b
        if held is None:
            blocks.pop("reaction_heat", None)
        fields = {fname: _field_array(b, fname, mesh.n_nodes) for fname, b in blocks.items()}
        if k == "mode":
            gm = next((m for m in map(_generalised_mass, g) if m is not None), None)
            if gm is not None and gm > 0 and abs(gm - 1.0) > 1e-12:
                fields = {fname: arr if fname == FIELD_MAP["ERROR"] else arr / math.sqrt(gm)
                          for fname, arr in fields.items()}  # all but the percentage are linear in the mode
        if touched is not None:
            for b in g:
                if b.name == "CONTACT" and b.n_nodes:
                    fields.update(_contact_arrays(b, touched))
        step = ResultStep(index=i, kind=k, value=float(value), label=label, node_fields=fields)  # type: ignore[arg-type]
        _reactions(step, support_mask, applied_force, held, applied_heat, transient=g[0].ictype == 1)
        steps.append(step)
    return steps


def _reactions(step: ResultStep, supported: np.ndarray | None, applied_force: StepValues | None,
               held: np.ndarray | None, applied_heat: StepValues | None, *, transient: bool) -> None:
    """Turn CalculiX's nodal force and heat in the step's fields into the reactions of the results contract."""
    fields = step.node_fields
    linear_mode = step.kind in ("mode", "buckling_mode")

    def applied(values: StepValues | None, shape: tuple[int, ...], what: str) -> np.ndarray | float:
        if values is None or linear_mode:
            return 0.0
        out = np.asarray(values(step) if callable(values) else values, dtype=np.float64)
        if out.shape != shape:
            raise InputError(f"{what} must have shape {shape}, not {out.shape}")
        return out

    force = fields.get("reaction_force")
    if force is not None:
        if supported is None:
            if not linear_mode:
                log.warning("step %d: reaction_force holds CalculiX's internal nodal force, applied loads included; "
                            "pass supported= for reactions", step.index)
        else:
            fields["reaction_force"] = np.where(supported, force - applied(applied_force, force.shape, "applied_force"), 0.0)
    heat = fields.get("reaction_heat")
    if heat is not None and held is not None:
        if transient and not callable(applied_heat):
            log.warning("step %d: no reaction_heat, because CalculiX's nodal heat leaves out the stored heat of a "
                        "transient; pass applied_heat= as a function that includes it", step.index)
            del fields["reaction_heat"]
        else:
            fields["reaction_heat"] = np.where(held, heat - applied(applied_heat, heat.shape, "applied_heat"), 0.0)


def _generalised_mass(block: FrdBlock) -> float | None:
    tok = block.params.get("GM", "").split()
    try:
        return float(tok[0]) if tok else None
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------- summary
def summarise(frd: FrdData) -> dict[str, Any]:
    """What the file holds, JSON-safe, for debugging."""
    blocks = []
    for b in frd.blocks:
        with np.errstate(all="ignore"):
            finite = np.isfinite(b.values)
            vmin = [float(np.min(b.values[finite[:, j], j])) if finite[:, j].any() else None
                    for j in range(b.values.shape[1])]
            vmax = [float(np.max(b.values[finite[:, j], j])) if finite[:, j].any() else None
                    for j in range(b.values.shape[1])]
        blocks.append({
            "name": b.name, "components": list(b.components), "step": b.step, "increment": b.increment,
            "output": b.output, "ictype": b.ictype, "ictype_name": ICTYPE_NAMES.get(b.ictype, "?"),
            "analysis": b.analysis, "value": b.value, "mode": b.mode, "n_nodes": b.n_nodes,
            "n_nonfinite": int((~np.isfinite(b.values)).sum()), "min": vmin, "max": vmax,
        })
    return {
        "path": frd.path,
        "model_name": frd.model_name,
        "version": frd.user.get("VERSION", ""),
        "complete": frd.complete,
        "binary": frd.binary,
        "n_nodes": int(frd.node_ids.shape[0]),
        "node_id_range": [int(frd.node_ids.min()), int(frd.node_ids.max())] if frd.node_ids.size else None,
        "elements": {FRD_ELEMENT_NAMES.get(e.frd_type, str(e.frd_type)): int(e.ids.shape[0]) for e in frd.elements},
        "n_blocks": len(frd.blocks),
        "block_names": sorted({b.name for b in frd.blocks}),
        "steps": sorted({b.step for b in frd.blocks}),
        "n_output_events": len(_group_blocks(frd)),
        "blocks": blocks,
        "warnings": list(frd.warnings),
    }
