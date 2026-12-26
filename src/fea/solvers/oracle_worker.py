"""Oracle worker: MUMPS and CHOLMOD inside the oracle environment, driven over a pipe.

Runs under the oracle environment's own Python. It may import only the standard library, NumPy,
SciPy, the MUMPS DLLs (through ctypes) and ``sksparse``; it never imports ``fea``.

Protocol: every message is a 4-byte little-endian length followed by UTF-8 JSON. Requests arrive on
stdin, replies leave on the original stdout. File descriptor 1 is pointed at stderr before any
library loads, so Fortran or C output cannot corrupt the channel. Matrices and right-hand sides
travel through ``multiprocessing.shared_memory`` blocks that the parent creates and owns; the worker
only attaches, reads or writes, and closes them.

MUMPS is called through ``dmumps_c``/``smumps_c`` with a ctypes copy of ``DMUMPS_STRUC_C`` from the
5.8.2 headers, because python-mumps cannot pass a user ordering and the conda-forge win-64 build has
no METIS, SCOTCH or PORD inside. Nested-dissection orderings come from CHOLMOD's METIS and reach
MUMPS through PERM_IN.

The worker exits when stdin closes, when it receives ``shutdown``, or when the parent process dies.
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import os
import struct
import sys
import threading
import time
import traceback
from multiprocessing import shared_memory

PROTOCOL_VERSION = 1
EXIT_PARENT_GONE = 3
_HEADER = struct.Struct("<I")
#: Largest request frame accepted (requests are small JSON; arrays travel through shared memory).
MAX_FRAME_BYTES = 64 * 1024 * 1024
#: MUMPS (MUMPS_INT) and the index arrays handed to CHOLMOD are 32-bit: orders, counts of right-hand sides
#: and every row and column index must fit, and are checked before anything is narrowed.
MAX_NATIVE_INT = 2**31 - 1
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_THREAD_LIMIT_VARS = ("OMP_THREAD_LIMIT", "MKL_THREADING_LAYER", "MKL_DYNAMIC")

#: Refuse a factorization whose estimated memory exceeds this share of the free physical memory.
MEMORY_GUARD_FRACTION = 0.9
#: MUMPS -8/-9 (workspace too small): double ICNTL(14) at most this many times.
MAX_MEMORY_RETRIES = 4
#: MUMPS ``comm_fortran`` value for the sequential build (USE_COMM_WORLD in the MUMPS examples).
_USE_COMM_WORLD = -987654
_MUMPS_ORDERINGS = {"amd": 0, "amf": 2, "scotch": 3, "pord": 4, "qamd": 6, "auto": 7}  # METIS is not built in
_MUMPS_ORDERING_NAMES = {0: "amd", 1: "user", 2: "amf", 3: "scotch", 4: "pord", 5: "metis", 6: "qamd"}
_CHOLMOD_PERM_ORDERINGS = ("metis", "nesdis")  # computed by CHOLMOD and handed to MUMPS as PERM_IN

# MUMPS error codes (INFOG(1)) -> (stable code, plain words). From the MUMPS 5.8 user guide, section 8.
_MUMPS_ERRORS = {
    -5: ("out_of_memory", "not enough memory during analysis"),
    -6: ("matrix_singular", "the matrix is structurally singular"),
    -7: ("out_of_memory", "not enough memory during analysis"),
    -8: ("out_of_memory", "integer workspace too small for factorization"),
    -9: ("out_of_memory", "real workspace too small for factorization"),
    -10: ("matrix_singular", "the matrix is numerically singular"),
    -13: ("out_of_memory", "a memory allocation failed"),
    -16: ("solver_error", "N is out of range"),
    -17: ("out_of_memory", "internal send buffer too small"),
    -19: ("out_of_memory", "the maximum allowed memory (ICNTL(23)) is too small"),
    -20: ("out_of_memory", "internal reception buffer too small"),
    -22: ("solver_error", "a pointer array has the wrong size or is missing"),
    -40: (
        "not_positive_definite",
        "the matrix was declared positive definite but a negative or null pivot appeared",
    ),
}

#: Positive INFOG(1) values are warnings and add up. Bit +1 says that entries with an index out of range
#: were ignored (INFOG(2) counts them): the matrix was altered, so it is treated as an error. The other
#: bits belong to error analysis and iterative refinement, which this worker does not switch on; they
#: are kept in ``stats["warnings"]`` with the phase that returned them.
_MUMPS_WARN_INDEX_OUT_OF_RANGE = 1

np = None  # NumPy, imported after the thread variables are set
sp = None  # scipy.sparse
cholmod = None  # sksparse.cholmod


class WorkerFailure(Exception):
    """A failure reported to the parent with a stable code."""

    def __init__(self, message: str, code: str = "solver_error", kind: str = "solver", **details):
        super().__init__(message)
        self.code = code
        self.kind = kind
        self.details = details


# --------------------------------------------------------------------------------------------------
# Process plumbing


def _configure_threads(threads: int) -> None:
    """Request the thread count from every threading runtime before any of them loads.

    This is a request: an inherited limit (``OMP_THREAD_LIMIT``, an affinity mask) can still hold a
    runtime below it. ``_thread_report`` says what is in effect.
    """
    for var in _THREAD_VARS:
        os.environ[var] = str(threads)
    os.environ.setdefault("MKL_THREADING_LAYER", "INTEL")


def check_dimensions(n: int, nrhs: int = 1) -> None:
    """Refuse an order or a count of right-hand sides that does not fit the native 32-bit integers."""
    if not 1 <= n <= MAX_NATIVE_INT:
        raise WorkerFailure(
            f"matrix order {n} is outside 1..{MAX_NATIVE_INT}, the range of this MUMPS and CHOLMOD build",
            code="invalid_input",
            kind="input",
        )
    if not 1 <= nrhs <= MAX_NATIVE_INT:
        raise WorkerFailure(
            f"{nrhs} right-hand sides is outside 1..{MAX_NATIVE_INT}", code="invalid_input", kind="input"
        )


def _protect_stdout():
    """Return a private binary stream on the original stdout and point fd 1 at stderr."""
    sys.stdout.flush()
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def _watch_parent(ppid: int) -> None:
    """Exit hard when the parent process ends (ctypes calls release the GIL, so this runs mid-solve)."""
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        handle = k32.OpenProcess(0x00100000, 0, ppid)  # SYNCHRONIZE
        if not handle:
            os._exit(EXIT_PARENT_GONE)
        k32.WaitForSingleObject(handle, 0xFFFFFFFF)
        os._exit(EXIT_PARENT_GONE)
    while True:
        if os.getppid() != ppid:
            os._exit(EXIT_PARENT_GONE)
        time.sleep(0.5)


def _read_frame(stream) -> dict | None:
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        return None
    (length,) = _HEADER.unpack(header)
    if length > MAX_FRAME_BYTES:  # not a request of this protocol: treat the channel as closed
        print(f"oracle worker: request frame of {length} bytes refused", file=sys.stderr, flush=True)
        return None
    payload = stream.read(length)
    if len(payload) < length:
        return None
    return json.loads(payload.decode("utf-8"))


def _write_frame(stream, message: dict) -> None:
    payload = json.dumps(message).encode("utf-8")
    stream.write(_HEADER.pack(len(payload)) + payload)
    stream.flush()


def _memory_status() -> dict:
    """Free physical memory and this process's peak and current working set, in bytes."""
    out: dict = {}
    if os.name != "nt":
        return out

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in (
                "total_phys",
                "avail_phys",
                "total_pf",
                "avail_pf",
                "total_virt",
                "avail_virt",
                "avail_ext",
            )
        ]

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t)
            for name in ("peak_ws", "ws", "qpp", "qp", "qpnp", "qnp", "pagefile", "peak_pagefile")
        ]

    k32 = ctypes.WinDLL("kernel32")
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if k32.GlobalMemoryStatusEx(ctypes.byref(status)):
        out["total_physical_bytes"] = int(status.total_phys)
        out["available_physical_bytes"] = int(status.avail_phys)
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        out["worker_rss_bytes"] = int(pmc.ws)
        out["worker_peak_rss_bytes"] = int(pmc.peak_ws)
        out["worker_peak_commit_bytes"] = int(pmc.peak_pagefile)
    return out


def _affinity_cpus() -> list[int] | None:
    """Processors this process may use, numbered inside its primary processor group (Windows only)."""
    if os.name != "nt":
        return None
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
        return None
    return [i for i in range(64) if mask.value >> i & 1]


def _check_memory(estimate_bytes: float, limit_bytes: float | None, what: str) -> None:
    """Refuse a factorization that would not fit in memory: in the free physical memory (less a reserve), nor in
    ``limit_bytes`` when a limit was given. A limit never replaces the look at what is free."""
    avail = _memory_status().get("available_physical_bytes")
    free_bytes = None if avail is None else MEMORY_GUARD_FRACTION * avail
    limited_by = "limit" if limit_bytes is not None and (free_bytes is None or limit_bytes <= free_bytes) else "free_memory"
    if limited_by == "free_memory":
        limit_bytes = free_bytes
    if limit_bytes is None:
        return
    if estimate_bytes > limit_bytes:
        raise WorkerFailure(
            f"{what} needs about {estimate_bytes / 2**30:.3g} GiB, more than the {limit_bytes / 2**30:.3g} GiB allowed",
            code="out_of_memory",
            estimate_bytes=float(estimate_bytes),
            limit_bytes=float(limit_bytes),
            limited_by=limited_by,
        )


def _mkl_info() -> dict:
    """MKL version and thread count as MKL itself reports them (empty when MKL is absent)."""
    try:
        mkl = ctypes.CDLL("mkl_rt.3.dll" if os.name == "nt" else "libmkl_rt.so")
    except OSError:
        return {}
    buf = ctypes.create_string_buffer(256)
    mkl.mkl_get_version_string(buf, 256)
    return {
        "mkl_version": buf.value.decode(errors="replace").strip(),
        "mkl_max_threads": int(mkl.MKL_Get_Max_Threads()),
        "mkl_dynamic": bool(mkl.MKL_Get_Dynamic()),
    }


def _omp_thread_limit() -> int | None:
    """``omp_get_thread_limit()`` of the Intel OpenMP runtime that MKL uses, or None when it is absent.

    ``OMP_THREAD_LIMIT`` (and the KMP limits) cap a team below what MKL reports as its maximum: with a
    limit of 1 and 8 threads requested, MKL still reports 8 and a matrix product runs 7 times slower.
    """
    if os.environ.get("MKL_THREADING_LAYER", "INTEL").upper() != "INTEL":
        return None
    try:
        lib = ctypes.CDLL("libiomp5md.dll" if os.name == "nt" else "libiomp5.so")
        return int(lib.omp_get_thread_limit())
    except OSError, AttributeError:
        return None


def _thread_report(requested: int) -> dict:
    """The thread count asked for and the one in effect (the smallest limit a runtime reports)."""
    out = {"threads_requested": requested}
    out.update(_mkl_info())
    limit = _omp_thread_limit()
    if limit is not None:
        out["omp_thread_limit"] = limit
    limits = [requested] + [v for v in (out.get("mkl_max_threads"), limit) if v]
    out["threads_effective"] = max(1, min(limits))
    out["threads"] = out["threads_effective"]
    return out


# --------------------------------------------------------------------------------------------------
# Shared memory


class _Attached:
    """Attach to the parent's shared-memory blocks; ``close`` drops every view first."""

    def __init__(self):
        self._blocks: list[shared_memory.SharedMemory] = []
        self._views: list = []

    def array(self, spec: dict, order: str = "C"):
        block = shared_memory.SharedMemory(name=spec["name"], create=False, track=False)
        self._blocks.append(block)
        try:
            view = np.ndarray(tuple(spec["shape"]), dtype=np.dtype(spec["dtype"]), buffer=block.buf, order=order)
        except (TypeError, ValueError) as exc:  # the block is smaller than the array it is said to hold
            raise WorkerFailure(
                f"shared-memory block '{spec['name']}' cannot hold shape {spec['shape']} of {spec['dtype']}: {exc}",
                code="invalid_input",
                kind="input",
            ) from exc
        self._views.append(view)
        return view

    def close(self) -> None:
        self._views.clear()
        while self._blocks:
            self._blocks.pop().close()


def _matrix_arrays(att: _Attached, msg: dict) -> tuple:
    """Attach the compressed arrays of a request and check them before anything is narrowed or handed on.

    The native libraries take 32-bit indices and trust them: an index outside ``0..n-1`` makes METIS and
    CHOLMOD read outside their arrays, MUMPS only warns and drops the entry, and a 64-bit index above
    2**31 would wrap into range when narrowed. So the order, the lengths and the index range are checked
    here, on the 64- or 32-bit arrays as they arrive.
    """
    n = int(msg["n"])
    check_dimensions(n)
    indptr, indices, data = (att.array(msg["arrays"][key]) for key in ("indptr", "indices", "data"))
    bad = None
    if indptr.ndim != 1 or len(indptr) != n + 1:
        bad = f"the index pointer has {indptr.size} entries, expected {n + 1}"
    elif int(indptr[0]) != 0 or (n and int(np.diff(indptr).min()) < 0):
        bad = "the index pointer must start at 0 and never decrease"
    elif indices.ndim != 1 or data.ndim != 1 or len(indices) != int(indptr[-1]) or len(data) != len(indices):
        bad = (
            f"{len(indices)} indices and {len(data)} values were sent, "
            f"but the index pointer ends at {int(indptr[-1])}"
        )
    elif len(indices) and not (0 <= int(indices.min()) and int(indices.max()) < n):
        bad = (
            f"row or column indices run from {int(indices.min())} to {int(indices.max())}, "
            f"outside 0..{n - 1}"
        )
    if bad:
        del indptr, indices, data
        raise WorkerFailure(f"the matrix arrays are not a valid compressed matrix: {bad}",
                            code="invalid_input", kind="input")  # fmt: skip
    return n, indptr, indices, data


def _load_lower(msg: dict, dtype) -> tuple:
    """Lower triangle of a symmetric matrix as CSC arrays plus each entry's column: (indptr, rows, vals, cols).

    CSR and CSC arrays of a symmetric matrix are the same arrays, so the arrays are read as CSC whatever
    the format. With both triangles stored, the entries with row >= column are kept (the lower triangle
    of a CSC matrix, the upper triangle of a CSR one: equal for a symmetric matrix, and symmetry is not
    checked). With only one triangle stored, that triangle is the matrix: when it is the one above the
    diagonal of the CSC view it is mirrored. sksparse 0.5.1 reads the lower part by default
    (``CholeskyFactor`` and ``metis``, whatever the docstrings say; measured). Each off-diagonal pair is
    kept exactly once, and only the kept part is copied out of shared memory.
    """
    att = _Attached()
    try:
        n, indptr, indices, data = _matrix_arrays(att, msg)
        cols = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
        keep = indices >= cols
        mirror = int(np.count_nonzero(indices > cols)) == 0 and int(np.count_nonzero(keep)) < len(indices)
        if mirror:  # nothing below the diagonal, something above it: the other triangle was stored
            upper = sp.coo_array((data.astype(dtype), (cols, indices.astype(np.int32))), shape=(n, n))
        else:
            cols = cols[keep]
            rows = indices[keep].astype(np.int32)
            vals = data[keep].astype(dtype)
        del indptr, indices, data, keep
    finally:
        att.close()
    if mirror:  # entry (i, j) with i < j of the CSC view becomes (j, i): sort it into columns
        lower = upper.tocsc()
        lower.sort_indices()
        indptr_l = lower.indptr.astype(np.int64)
        rows, vals = lower.indices.astype(np.int32), lower.data
        cols = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr_l))
        return indptr_l, rows, vals, cols
    counts = np.bincount(cols, minlength=n)
    indptr_l = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr_l[1:])
    return indptr_l, rows, vals, cols


def _load_general(msg: dict, dtype) -> tuple:
    """All entries of an unsymmetric matrix as 0-based COO (rows, cols, vals)."""
    att = _Attached()
    try:
        n, indptr, indices, data = _matrix_arrays(att, msg)
        major = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
        minor = indices.astype(np.int32)
        vals = data.astype(dtype)
        del indptr, indices, data
    finally:
        att.close()
    return (major, minor, vals) if msg["format"] == "csr" else (minor, major, vals)


# --------------------------------------------------------------------------------------------------
# MUMPS through ctypes


def _mumps_struct(real):
    """ctypes mirror of ``DMUMPS_STRUC_C`` / ``SMUMPS_STRUC_C`` in MUMPS 5.8.2 (32-bit MUMPS_INT)."""
    c_int, c_int64, ptr = ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    ints = lambda *names: [(name, c_int) for name in names]  # noqa: E731
    ptrs = lambda *names: [(name, ptr) for name in names]  # noqa: E731
    fields = (
        ints("sym", "par", "job", "comm_fortran")
        + [
            ("icntl", c_int * 60),
            ("keep", c_int * 500),
            ("cntl", real * 15),
            ("dkeep", real * 230),
            ("keep8", c_int64 * 150),
        ]
        + ints("n", "nblk", "nz_alloc", "nz")
        + [("nnz", c_int64)]
        + ptrs("irn", "jcn", "a")
        + ints("nz_loc")
        + [("nnz_loc", c_int64)]
        + ptrs("irn_loc", "jcn_loc", "a_loc")
        + ints("nelt")
        + ptrs(
            "eltptr",
            "eltvar",
            "a_elt",
            "blkptr",
            "blkvar",
            "perm_in",
            "sym_perm",
            "uns_perm",
            "colsca",
            "rowsca",
        )
        + ints("colsca_from_mumps", "rowsca_from_mumps")
        + ptrs("colsca_loc", "rowsca_loc", "rowind", "colind", "pivots")
        + ptrs("rhs", "redrhs", "rhs_sparse", "sol_loc", "rhs_loc", "rhsintr")
        + ptrs("irhs_sparse", "irhs_ptr", "isol_loc", "irhs_loc", "glob2loc_rhs", "glob2loc_sol")
        + ints("nrhs", "lrhs", "lredrhs", "nz_rhs", "lsol_loc", "nloc_rhs", "lrhs_loc", "nsol_loc")
        + ints("schur_mloc", "schur_nloc", "schur_lld", "mblock", "nblock", "nprow", "npcol", "ld_rhsintr")
        + [("info", c_int * 80), ("infog", c_int * 80), ("rinfo", real * 40), ("rinfog", real * 40)]
        + ints("deficiency")
        + ptrs("pivnul_list", "mapping", "singular_values")
        + ints("size_schur")
        + ptrs("listvar_schur", "schur", "wk_user")
        + [
            ("version_number", ctypes.c_char * 32),
            ("ooc_tmpdir", ctypes.c_char * 1024),
            ("ooc_prefix", ctypes.c_char * 256),
        ]
        + [("write_problem", ctypes.c_char * 1024)]
        + ints("lwk_user")
        + [
            ("save_dir", ctypes.c_char * 1024),
            ("save_prefix", ctypes.c_char * 256),
            ("metis_options", c_int * 40),
        ]
        + ints("instance_number")
    )
    return type("MumpsStruc", (ctypes.Structure,), {"_fields_": fields})


class _MumpsApi:
    """One MUMPS arithmetic: the struct type, the C entry point and the NumPy dtype."""

    _cache: dict[str, _MumpsApi] = {}

    def __init__(self, arith: str):
        real = ctypes.c_double if arith == "d" else ctypes.c_float
        self.dtype = np.float64 if arith == "d" else np.float32
        self.struc = _mumps_struct(real)
        libdir = (
            os.path.join(sys.prefix, "Library", "bin") if os.name == "nt" else os.path.join(sys.prefix, "lib")
        )
        name = f"{arith}mumps.dll" if os.name == "nt" else f"lib{arith}mumps_seq.so"
        lib = ctypes.CDLL(os.path.join(libdir, name))
        self.call = getattr(lib, f"{arith}mumps_c")
        self.call.argtypes = [ctypes.POINTER(self.struc)]
        self.call.restype = None

    @classmethod
    def get(cls, arith: str) -> _MumpsApi:
        if arith not in cls._cache:
            cls._cache[arith] = cls(arith)
        return cls._cache[arith]


def _mumps_count(value: int) -> int:
    """MUMPS reports large counts as negative millions."""
    return int(value) if value >= 0 else int(-value) * 1_000_000


class MumpsFactor:
    """One MUMPS instance: analysis, factorization, solves, and exactly one JOB=-2."""

    def __init__(self, n: int, kind: str, irn, jcn, vals, options: dict):
        check_dimensions(n)
        # Everything that can fail on a bad option happens before JOB=-1, so no instance is left behind.
        try:
            threads = int(options.get("threads") or 0)
            pivot = options.get("pivot_threshold")
            pivot = None if pivot is None else float(pivot)
            static = options.get("static_pivoting")
            static = None if static is None else float(static)
        except (TypeError, ValueError) as exc:
            raise WorkerFailure(f"bad MUMPS option: {exc}", code="invalid_input", kind="input") from exc
        if pivot is not None and not 0.0 <= pivot <= 1.0:  # also refuses NaN
            raise WorkerFailure(
                f"pivot_threshold must be in [0, 1], got {pivot}", code="invalid_input", kind="input"
            )
        if static is not None and not 0.0 <= static < float("inf"):  # also refuses NaN
            raise WorkerFailure(
                f"static_pivoting must be 0 (automatic threshold) or a positive threshold, got {static}",
                code="invalid_input",
                kind="input",
            )
        if len(irn) != len(vals) or len(jcn) != len(vals):
            raise WorkerFailure(
                f"MUMPS needs one row and one column index per value, got {len(irn)}, {len(jcn)}, {len(vals)}",
                code="invalid_input",
                kind="input",
            )
        self.n = n
        self.kind = kind
        self.precision = options.get("precision", "double")
        self.api = _MumpsApi.get("s" if self.precision == "single" else "d")
        self.options = options
        # MUMPS keeps pointers to these arrays; they live as long as the instance does.
        self.irn, self.jcn = irn, jcn
        self.vals = np.ascontiguousarray(vals, dtype=self.api.dtype)
        self.perm_in = None
        self.timings: dict[str, float] = {}
        self.refactorizations = 0  # numerical factorizations on the kept analysis since the first one
        self.warnings: list[dict] = []  # positive INFOG(1) values, with the phase that returned them
        self.ordering_label = ""
        self._estimate_mb = 0  # INFOG(17) after analysis, and the ICNTL(14) it was computed with
        self._estimate_icntl14 = 0
        self.s = self.api.struc()
        self.s.sym = {"spd": 1, "sym": 2, "general": 0}[kind]
        self.s.par = 1
        self.s.comm_fortran = _USE_COMM_WORLD
        self.alive = False
        self._call(-1, "init")
        self.alive = True
        try:
            icntl = self.s.icntl
            icntl[0], icntl[1], icntl[2], icntl[3] = 6, 0, 0, 1  # errors to (redirected) stdout only
            icntl[15] = threads  # ICNTL(16): OpenMP threads (ignored by a build without OpenMP)
            if pivot is not None:
                self.s.cntl[0] = pivot  # CNTL(1)
            if static is not None:
                self.s.cntl[3] = static  # CNTL(4): tiny pivots are replaced (counted in INFOG(25)), not delayed
            self.s.n = n
            self.s.nz = 0
            self.s.nnz = len(self.vals)
            self.s.irn = self.irn.ctypes.data
            self.s.jcn = self.jcn.ctypes.data
            self.s.a = self.vals.ctypes.data
        except BaseException:
            self.free()
            raise

    def _call(self, job: int, phase: str) -> float:
        self.s.job = job
        t0 = time.perf_counter()
        self.api.call(ctypes.byref(self.s))
        elapsed = time.perf_counter() - t0
        info1, info2 = int(self.s.infog[0]), int(self.s.infog[1])
        if info1 < 0:
            code, words = _MUMPS_ERRORS.get(info1, ("solver_error", "MUMPS failed"))
            raise WorkerFailure(
                f"MUMPS {phase}: {words} (INFOG(1)={info1}, INFOG(2)={info2})",
                code=code,
                kind="mumps",
                infog1=info1,
                infog2=info2,
                phase=phase,
            )
        if info1 > 0:  # a warning: the next call overwrites it, so it is kept or acted on here
            if info1 & _MUMPS_WARN_INDEX_OUT_OF_RANGE:
                raise WorkerFailure(
                    f"MUMPS {phase}: {info2} matrix entries have a row or column index out of range and "
                    f"were ignored, so a different matrix would be factorized (INFOG(1)=+{info1})",
                    code="invalid_input",
                    kind="input",
                    infog1=info1,
                    infog2=info2,
                    phase=phase,
                )
            warning = {"phase": phase, "infog1": info1, "infog2": info2}
            if warning not in self.warnings:
                self.warnings.append(warning)
        return elapsed

    def analyse(self, ordering: str, perm: object | None, memory_limit: float | None) -> None:
        if perm is not None:
            self.perm_in = np.empty(self.n, dtype=np.int32)
            self.perm_in[perm] = np.arange(1, self.n + 1, dtype=np.int32)  # PERM_IN(i) = pivot position of i
            self.s.perm_in = self.perm_in.ctypes.data
            self.s.icntl[6] = 1
            self.ordering_label = f"{ordering} (CHOLMOD, PERM_IN)"
        else:
            self.s.icntl[6] = _MUMPS_ORDERINGS[ordering]
        self.timings["analyse_mumps"] = self._call(1, "analysis")
        used = _MUMPS_ORDERING_NAMES.get(int(self.s.infog[6]), str(int(self.s.infog[6])))
        if perm is None:
            self.ordering_label = used if used == ordering else f"{used} (asked for {ordering})"
        self._estimate_mb = int(self.s.infog[16])  # INFOG(17), computed with the ICNTL(14) of this moment
        self._estimate_icntl14 = int(self.s.icntl[13])
        _check_memory(self._estimate_mb * 1e6, memory_limit, "the MUMPS factorization")

    def factorize(self, memory_limit: float | None = None) -> None:
        """Numerical factorization. After "workspace too small" the relaxation ICNTL(14) is doubled and the
        factorization repeated, but only while the larger workspace still passes the memory check."""
        for attempt in range(MAX_MEMORY_RETRIES + 1):
            try:
                self.timings["factor"] = self._call(2, "factorization")
                return
            except WorkerFailure as exc:
                if exc.details.get("infog1") not in (-8, -9) or attempt >= MAX_MEMORY_RETRIES:
                    raise
                relaxation = max(2 * int(self.s.icntl[13]), 20)  # ICNTL(14): memory relaxation in percent
                # the analysis estimate grows with the relaxation it was computed for
                projected = self._estimate_mb * 1e6 * (100 + relaxation) / (100 + self._estimate_icntl14)
                _check_memory(projected, memory_limit, f"the MUMPS factorization with {relaxation} % more workspace")
                self.s.icntl[13] = relaxation

    def check_definite(self) -> None:
        """A matrix factorized as positive definite must have no negative pivot (MUMPS only counts them)."""
        if self.kind == "spd" and self.s.infog[11] > 0:
            neg = int(self.s.infog[11])
            raise WorkerFailure(
                f"the matrix is not positive definite: MUMPS found {neg} negative pivots",
                code="not_positive_definite",
                negative_pivots=neg,
            )

    def refactorize(self, msg: dict) -> None:
        """New values on the same pattern: the analysis (ordering, symbolic factorization, mapping) is kept
        and only the numerical factorization (JOB=2) is repeated.

        The pattern is compared entry by entry before anything changes, so a different matrix is refused
        with the old factor intact (``factor_kept``). A failure of the factorization itself is raised
        without that mark: the caller then frees this instance.
        """
        t0 = time.perf_counter()
        if self.kind == "general":
            rows, cols, vals = _load_general(msg, self.api.dtype)
        else:
            _, rows, vals, cols = _load_lower(msg, self.api.dtype)
        rows += 1  # as stored: MUMPS indices are 1-based
        cols += 1
        if len(vals) != len(self.vals) or not (np.array_equal(rows, self.irn) and np.array_equal(cols, self.jcn)):
            raise WorkerFailure(
                f"the new matrix has another sparsity pattern ({len(vals)} entries read, {len(self.vals)} factorized)",
                code="pattern_mismatch",
                kind="input",
                factor_kept=True,
            )
        del rows, cols
        self.vals[:] = vals  # in place: MUMPS holds the address of this array
        self.timings = {"prepare": time.perf_counter() - t0, "ordering": 0.0, "analyse": 0.0, "analyse_mumps": 0.0}
        self.warnings = []
        self.factorize(msg.get("options", {}).get("memory_limit_bytes"))
        self.check_definite()
        self.refactorizations += 1

    def solve(self, rhs) -> float:
        """Solve in place; ``rhs`` is a Fortran-ordered (n, k) array of this instance's dtype."""
        if rhs.ndim != 2 or rhs.shape[0] != self.n or not rhs.flags.f_contiguous:
            raise WorkerFailure(
                f"MUMPS needs a Fortran-ordered right-hand side of shape ({self.n}, k), got {rhs.shape}",
                code="invalid_input",
                kind="input",
            )
        check_dimensions(self.n, rhs.shape[1])
        self.s.rhs = rhs.ctypes.data
        self.s.nrhs = rhs.shape[1]
        self.s.lrhs = self.n
        self.s.icntl[19] = 0  # ICNTL(20): dense right-hand sides
        self.s.icntl[20] = 0  # ICNTL(21): centralized solution
        try:
            return self._call(3, "solve")
        finally:
            self.s.rhs = None

    def stats(self) -> dict:
        """Statistics with the standard keys of ``fea.solvers.base.Factorization.stats``.

        ``inertia`` is ``[positive, negative, zero]`` (a tuple on the parent's side) for a symmetric
        matrix factorized in double precision without perturbed pivots, else None. A single-precision or
        perturbed factor can miscount eigenvalues close to zero, so its pivot signs go to
        ``inertia_unverified`` and ``negative_pivots`` is None; for a matrix factorized as positive
        definite ``negative_pivots`` is 0, because any negative pivot is an error before this point.
        """
        g, r = self.s.infog, self.s.rinfog
        symmetric = self.kind != "general"
        exact = self.precision != "single"
        perturbed = int(g[24])  # INFOG(25): tiny pivots replaced by static pivoting (off by default: 0)
        signs = None
        if symmetric:
            negative, null = int(g[11]), int(g[27])  # INFOG(12), INFOG(28): negative and null pivots
            signs = [self.n - negative - null, negative, null]
        reliable = symmetric and exact and perturbed == 0
        if self.kind == "spd":
            negative_pivots = 0
        else:
            negative_pivots = signs[1] if reliable else None
        return {
            "backend": "mumps",
            "mumps_version": self.s.version_number.decode(errors="replace"),
            "precision": "fp32" if self.precision == "single" else "fp64",
            "kind": self.kind,
            "ordering": self.ordering_label,
            "nnz_factor": _mumps_count(g[28]),  # INFOG(29)
            "nnz_factor_estimate": _mumps_count(g[19]),  # INFOG(20)
            "memory_bytes": int(g[21]) * 1_000_000,  # INFOG(22): MB effectively used in factorization
            "memory_allocated_bytes": int(g[18]) * 1_000_000,  # INFOG(19)
            "memory_estimate_bytes": int(g[16]) * 1_000_000,  # INFOG(17)
            "flops_factor": float(r[2]),  # RINFOG(3)
            "flops_estimate": float(r[0]),  # RINFOG(1)
            "negative_pivots": negative_pivots,
            "inertia": signs if reliable else None,
            "inertia_unverified": None if reliable else signs,
            "perturbed_pivots": perturbed,
            "offdiagonal_pivots": int(g[11]) if self.kind == "general" else None,
            "delayed_pivots": int(g[12]),  # INFOG(13)
            "tiny_pivots": perturbed,
            "static_pivoting": float(self.s.cntl[3]) if self.s.cntl[3] >= 0 else None,  # CNTL(4); None: off
            "refactorizations": self.refactorizations,
            "analysis_reused": self.refactorizations > 0,
            "warnings": list(self.warnings),
            "icntl14_memory_relaxation": int(self.s.icntl[13]),
        }

    def free(self) -> None:
        if self.alive:
            self.alive = False  # JOB=-2 twice aborts the whole process inside MUMPS, so never retry it
            self.s.job = -2
            self.api.call(ctypes.byref(self.s))
        self.irn = self.jcn = self.vals = self.perm_in = None


def _mumps_factorize(msg: dict) -> MumpsFactor:
    n, kind, options = int(msg["n"]), msg["kind"], msg.get("options", {})
    ordering = options.get("ordering") or "metis"
    if ordering not in _CHOLMOD_PERM_ORDERINGS and ordering not in _MUMPS_ORDERINGS:
        raise WorkerFailure(f"unknown MUMPS ordering '{ordering}'", code="invalid_input", kind="input")
    dtype = np.float32 if options.get("precision") == "single" else np.float64
    t0 = time.perf_counter()
    if kind == "general":
        rows, cols, vals = _load_general(msg, dtype)
    else:
        indptr_l, rows, vals, cols = _load_lower(msg, dtype)
    t_prepare = time.perf_counter() - t0

    perm = None
    t_order = 0.0
    if ordering in _CHOLMOD_PERM_ORDERINGS:
        t1 = time.perf_counter()
        if kind == "general":
            pattern = sp.coo_array((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsc()
            pattern = (pattern + pattern.T).tocsc()  # MUMPS orders the pattern of A + A^T too
        else:
            pattern = sp.csc_array((np.ones(len(rows)), rows, indptr_l), shape=(n, n))
        perm = np.asarray(
            cholmod.metis(pattern) if ordering == "metis" else cholmod.nesdis(pattern), dtype=np.int64
        )
        del pattern
        t_order = time.perf_counter() - t1
    if kind != "general":
        del indptr_l

    rows += 1  # MUMPS indices are 1-based
    cols += 1
    factor = MumpsFactor(n, kind, rows, cols, vals, options)
    try:
        factor.analyse(ordering, perm, options.get("memory_limit_bytes"))
        factor.factorize(options.get("memory_limit_bytes"))
    except BaseException:
        factor.free()
        raise
    factor.timings.update(
        prepare=t_prepare, ordering=t_order, analyse=t_order + factor.timings["analyse_mumps"]
    )
    try:
        factor.check_definite()
    except BaseException:
        factor.free()
        raise
    return factor


# --------------------------------------------------------------------------------------------------
# CHOLMOD


class CholmodFactor:
    """A CHOLMOD factor: LL^T, or simplicial LDL^T without pivoting when the matrix is not positive definite.

    LL^T is supernodal (BLAS-3, threaded) when CHOLMOD's analysis expects that to pay and simplicial for
    small or very sparse factors; ``stats()["factorization"]`` says which one was used.
    """

    def __init__(self, n: int, kind: str, factor, timings: dict, ordering: str, notes: list | None = None,
                 pattern: tuple | None = None):  # fmt: skip
        self.n = n
        self.kind = kind
        self.f = factor
        self.timings = timings
        self.ordering = ordering
        self.notes = list(notes or [])
        self.pattern = pattern  # (indptr, row indices) of the lower triangle that was analysed
        self.refactorizations = 0
        self.negative = 0  # a Cholesky factor exists only for a positive definite matrix
        self.zero = 0
        if not factor.is_ll:
            d = np.asarray(factor.D.diagonal())
            self.negative = int(np.count_nonzero(d < 0))
            self.zero = int(np.count_nonzero(d == 0))

    def refactorize(self, msg: dict) -> None:
        """New values on the same pattern: the numerical Cholesky factorization is repeated on the kept
        symbolic analysis (measured at 45,000 unknowns: 0.33 s of analysis saved next to 0.71 s of factorization).

        Only for an LL^T factor. The unpivoted LDL^T of an indefinite matrix is refused (``factor_kept``):
        the new matrix may be positive definite, and then a new factorization, which tries the fast
        Cholesky first, is tens of times faster than repeating the LDL^T. A changed pattern is refused the
        same way; a breakdown of the factorization is raised without the mark and the caller frees the factor.
        """
        if not self.f.is_ll or self.pattern is None:
            raise WorkerFailure(
                "this CHOLMOD factor is an unpivoted LDL^T: its analysis is not reused, the matrix is factorized anew",
                code="not_supported",
                kind="not_supported",
                factor_kept=True,
            )
        t0 = time.perf_counter()
        indptr_l, rows, vals, cols = _load_lower(msg, np.float64)
        del cols
        lower = sp.csc_array((vals, rows, indptr_l), shape=(self.n, self.n))
        del indptr_l, rows, vals
        if not (np.array_equal(lower.indptr, self.pattern[0]) and np.array_equal(lower.indices, self.pattern[1])):
            raise WorkerFailure(
                f"the new matrix has another sparsity pattern ({lower.nnz} entries in its lower triangle, "
                f"{len(self.pattern[1])} factorized)",
                code="pattern_mismatch",
                kind="input",
                factor_kept=True,
            )
        timings = {"prepare": time.perf_counter() - t0, "ordering": 0.0, "analyse": 0.0}
        t1 = time.perf_counter()
        try:
            self.f.factorize(lower)
        except cholmod.CholmodNotPositiveDefiniteError as exc:
            raise WorkerFailure(f"CHOLMOD: {exc}", code="not_positive_definite", kind="cholmod") from exc
        except cholmod.CholmodOutOfMemoryError as exc:
            raise WorkerFailure(f"CHOLMOD: {exc}", code="out_of_memory", kind="cholmod") from exc
        except cholmod.CholmodError as exc:
            raise WorkerFailure(f"CHOLMOD: {exc}", code="solver_error", kind="cholmod") from exc
        timings["factor"] = time.perf_counter() - t1
        self.timings = timings
        self.notes = []
        self.refactorizations += 1

    def solve(self, rhs) -> tuple:
        t0 = time.perf_counter()
        x = self.f.solve(rhs)
        return x, time.perf_counter() - t0

    def stats(self) -> dict:
        """Statistics with the standard keys of ``fea.solvers.base.Factorization.stats``."""
        nnz = int(self.f.nnz)
        return {
            "backend": "cholmod",
            "precision": "fp64",
            "kind": self.kind,
            "factorization": "LL^T supernodal"
            if self.f.is_super
            else ("LDL^T simplicial" if not self.f.is_ll else "LL^T simplicial"),
            "pivoting": "none",
            "ordering": str(self.f.order),
            "ordering_requested": self.ordering,
            "nnz_factor": nnz,
            "memory_bytes": nnz * 8,  # factor values only (CHOLMOD does not report its workspace)
            "negative_pivots": self.negative,
            "inertia": [self.n - self.negative - self.zero, self.negative, self.zero],
            "perturbed_pivots": 0,
            "rcond_estimate": float(self.f.rcond),
            "refactorizations": self.refactorizations,
            "analysis_reused": self.refactorizations > 0,
            "notes": list(self.notes),
        }

    def free(self) -> None:
        self.f = None


def _cholmod_factorize(msg: dict) -> CholmodFactor:
    """Factorize with CHOLMOD. A symmetric matrix that may be indefinite is tried as LL^T first.

    Measured on 3D elasticity with the same ordering and fill: the supernodal LL^T takes 0.9 s at 45,000
    unknowns and 2.4 s at 86,490 (8 threads), the simplicial LDL^T 24 s and 86 s. A tangent or a shifted
    stiffness that is declared "maybe indefinite" is usually positive definite, and then the Cholesky
    factor is the answer and proves the inertia (n, 0, 0). When Cholesky breaks down (at most the LL^T
    time is lost, under 4 percent of the LDL^T), the unpivoted simplicial LDL^T follows, unless its
    operation count is above ``ldl_max_flops``.
    """
    n, kind, options = int(msg["n"]), msg["kind"], msg.get("options", {})
    if kind == "general":
        raise WorkerFailure(
            "CHOLMOD factorizes symmetric matrices only", code="not_supported", kind="not_supported"
        )
    ordering = options.get("ordering") or "default"
    memory_limit = options.get("memory_limit_bytes")
    t0 = time.perf_counter()
    indptr_l, rows, vals, cols = _load_lower(msg, np.float64)
    del cols
    lower = sp.csc_array((vals, rows, indptr_l), shape=(n, n))
    del indptr_l, rows, vals
    pattern = (lower.indptr, lower.indices)  # kept with the factor: ``refactorize`` compares against it
    timings = {"prepare": time.perf_counter() - t0, "ordering": 0.0}
    notes: list[str] = []
    breakdown = None
    try:
        t1 = time.perf_counter()
        factor = cholmod.CholeskyFactor(lower, order=ordering, supernodal_mode="auto", lower=True)
        timings["analyse"] = time.perf_counter() - t1
        colcount = np.asarray(factor.colcount, dtype=np.float64)
        _check_memory(float(colcount.sum()) * 8.0 * 1.5, memory_limit, "the CHOLMOD factorization")
        t2 = time.perf_counter()
        try:
            factor.factorize(lower)
            timings["factor"] = time.perf_counter() - t2
        except cholmod.CholmodNotPositiveDefiniteError as exc:
            if kind == "spd":
                raise
            breakdown = str(exc)
            timings["cholesky_attempt"] = time.perf_counter() - t2
    except cholmod.CholmodNotPositiveDefiniteError as exc:
        raise WorkerFailure(f"CHOLMOD: {exc}", code="not_positive_definite", kind="cholmod") from exc
    except cholmod.CholmodOutOfMemoryError as exc:
        raise WorkerFailure(f"CHOLMOD: {exc}", code="out_of_memory", kind="cholmod") from exc
    except cholmod.CholmodError as exc:
        raise WorkerFailure(f"CHOLMOD: {exc}", code="solver_error", kind="cholmod") from exc
    if breakdown is not None:
        factor = _cholmod_ldl(lower, ordering, colcount, options, timings, breakdown)
        notes.append(f"not positive definite (Cholesky: {breakdown}); factorized as LDL^T without pivoting")
    return CholmodFactor(n, kind, factor, timings, ordering, notes, pattern)


def _cholmod_ldl(lower, ordering: str, colcount, options: dict, timings: dict, breakdown: str):
    """Simplicial LDL^T without pivoting: CHOLMOD's only factorization of an indefinite matrix (one thread)."""
    flops = float(np.sum(colcount * colcount))
    limit = options.get("ldl_max_flops")
    if limit is not None and flops > float(limit):
        raise WorkerFailure(
            f"CHOLMOD: the matrix is not positive definite (Cholesky: {breakdown}), and CHOLMOD's LDL^T "
            f"for indefinite matrices runs on one thread without BLAS: about {flops:.1e} operations here, "
            f"above the limit of {float(limit):.1e}",
            code="not_supported",
            kind="not_supported",
            flops=flops,
            ldl_max_flops=float(limit),
            hint="use MUMPS (LDL^T with pivoting, threaded BLAS), or CholmodSolver(ldl_max_flops=None) "
            "to run the slow factorization anyway",
        )
    try:
        t1 = time.perf_counter()
        factor = cholmod.CholeskyFactor(lower, order=ordering, supernodal_mode="simplicial", lower=True)
        timings["analyse"] += time.perf_counter() - t1
        t2 = time.perf_counter()
        factor.factorize(lower, ldl=True)
        timings["factor"] = time.perf_counter() - t2
    except cholmod.CholmodNotPositiveDefiniteError as exc:
        # CHOLMOD stops at a zero pivot. Without pivoting that is a breakdown of this factorization, not
        # proof of a singular matrix: [[0, 1], [1, 0]] has determinant -1 and a zero first pivot.
        raise WorkerFailure(
            f"CHOLMOD LDL^T (no pivoting) broke down at a zero pivot: {exc}",
            code="factorization_breakdown",
            kind="cholmod",
        ) from exc
    except cholmod.CholmodOutOfMemoryError as exc:
        raise WorkerFailure(f"CHOLMOD: {exc}", code="out_of_memory", kind="cholmod") from exc
    except cholmod.CholmodError as exc:
        raise WorkerFailure(f"CHOLMOD: {exc}", code="solver_error", kind="cholmod") from exc
    zero = int(np.count_nonzero(np.asarray(factor.D.diagonal()) == 0))
    if zero:
        raise WorkerFailure(
            f"CHOLMOD LDL^T (no pivoting) found {zero} zero pivots", code="factorization_breakdown", kind="cholmod"
        )
    return factor


# --------------------------------------------------------------------------------------------------
# Command loop


class Worker:
    """Holds the live factors and answers one request at a time."""

    def __init__(self, threads: int):
        self.threads = threads  # the count asked for; ``thread_report`` has the one in effect
        self.factors: dict[int, MumpsFactor | CholmodFactor] = {}
        self.next_id = 1
        self._thread_report: dict | None = None

    def thread_report(self) -> dict:
        """Requested and effective thread counts (asked of the runtimes once: they do not change later)."""
        if self._thread_report is None:
            self._thread_report = _thread_report(self.threads)
        return self._thread_report

    def hello(self) -> dict:
        import numpy
        import scipy

        out = {
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "thread_env": {var: os.environ.get(var) for var in _THREAD_VARS + _THREAD_LIMIT_VARS},
        }
        try:
            from importlib.metadata import version

            out["sksparse"] = version("scikit-sparse")
            out["python_mumps"] = version("python-mumps")
        except Exception:  # noqa: BLE001 - versions are informative only
            pass
        out.update(self.thread_report())  # threads (in effect), threads_requested, MKL and OpenMP limits
        return out

    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "factorize":
            return self.factorize(msg)
        if cmd == "refactorize":
            return self.refactorize(msg)
        if cmd == "solve":
            return self.solve(msg)
        if cmd == "stats":
            return self.stats(int(msg["factor_id"]))
        if cmd == "free":
            return self.free(msg.get("factor_ids", []))
        if cmd == "info":
            out = self.hello()
            out.update(_memory_status())
            out["live_factors"] = sorted(self.factors)
            out["affinity_cpus"] = _affinity_cpus()
            return out
        if cmd == "sleep":
            time.sleep(float(msg.get("seconds", 0.0)))
            return {}
        raise WorkerFailure(f"unknown command '{cmd}'", code="invalid_input", kind="input")

    def factorize(self, msg: dict) -> dict:
        backend = msg["backend"]
        if backend == "mumps":
            factor = _mumps_factorize(msg)
        elif backend == "cholmod":
            factor = _cholmod_factorize(msg)
        else:
            raise WorkerFailure(f"unknown backend '{backend}'", code="invalid_input", kind="input")
        try:  # a factor is published only once its reply is complete: nobody could free it otherwise
            stats = self._describe(factor)
        except BaseException:
            factor.free()
            raise
        fid = self.next_id
        self.next_id += 1
        self.factors[fid] = factor
        return {"factor_id": fid, "stats": stats}

    def refactorize(self, msg: dict) -> dict:
        """Factorize new values with the analysis of an existing factor; the factor keeps its id.

        A request that is refused before the factor is touched (another pattern, no reusable analysis)
        leaves the factor usable. Any other failure frees it, and the error says so (``factor_freed``):
        a half-updated factor must never answer a solve.
        """
        fid = int(msg["factor_id"])
        factor = self._get(fid)
        if int(msg["n"]) != factor.n:
            raise WorkerFailure(
                f"the new matrix has order {msg['n']}, the factorized one {factor.n}",
                code="pattern_mismatch",
                kind="input",
                factor_kept=True,
            )
        try:
            factor.refactorize(msg)
            stats = self._describe(factor)
        except BaseException as exc:
            if not (isinstance(exc, WorkerFailure) and exc.details.get("factor_kept")):
                self.factors.pop(fid, None)
                factor.free()
                if isinstance(exc, WorkerFailure):
                    exc.details["factor_freed"] = True
            raise
        return {"factor_id": fid, "stats": stats}

    def _get(self, fid: int):
        if fid not in self.factors:
            raise WorkerFailure(
                f"factor {fid} does not exist in this worker", code="factor_lost", kind="solver"
            )
        return self.factors[fid]

    def solve(self, msg: dict) -> dict:
        factor = self._get(int(msg["factor_id"]))
        # MUMPS is told that the block has ``factor.n`` rows: a smaller one would be read and written
        # past its end. So the descriptor is checked against the factor before any native call.
        spec = msg.get("rhs") or {}
        shape, dtype = spec.get("shape"), spec.get("dtype")
        ok = (
            isinstance(shape, list)
            and len(shape) == 2
            and all(isinstance(v, int) for v in shape)
            and shape[0] == factor.n
            and shape[1] >= 1
            and isinstance(dtype, str)
        )
        if ok:
            try:
                ok = np.dtype(dtype) == np.float64
            except TypeError:
                ok = False
        if not ok:
            raise WorkerFailure(
                f"the right-hand side must be a float64 block of shape ({factor.n}, k) with k >= 1, "
                f"got shape {shape} and dtype {dtype}",
                code="invalid_input",
                kind="input",
            )
        check_dimensions(factor.n, shape[1])
        att = _Attached()
        try:
            view = att.array(msg["rhs"], order="F")
            if isinstance(factor, MumpsFactor):
                rhs = np.array(view, dtype=factor.api.dtype, order="F", copy=True)
                elapsed = factor.solve(rhs)
                view[...] = rhs
            else:
                x, elapsed = factor.solve(np.asarray(view))
                view[...] = x.reshape(view.shape)
            del view
        finally:
            att.close()
        factor.timings["solve"] = elapsed
        return {"solve_s": elapsed}

    def _describe(self, factor) -> dict:
        out = factor.stats()
        out["n"] = factor.n
        report = self.thread_report()
        out["threads"] = report["threads"]  # in effect; equal to the request unless a runtime limit is lower
        out["threads_requested"] = report["threads_requested"]
        out["worker_pid"] = os.getpid()
        out["timings"] = {k: float(v) for k, v in factor.timings.items()}
        out.update(_memory_status())
        return out

    def stats(self, fid: int) -> dict:
        return {"stats": self._describe(self._get(fid))}

    def free(self, fids: list) -> dict:
        freed = []
        for fid in fids:
            factor = self.factors.pop(int(fid), None)
            if factor is not None:
                factor.free()
                freed.append(int(fid))
        return {"freed": freed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args(argv)

    _configure_threads(max(1, args.threads))
    faulthandler.enable(file=sys.stderr)
    proto_out = _protect_stdout()
    proto_in = sys.stdin.buffer
    if args.parent_pid:
        threading.Thread(
            target=_watch_parent, args=(args.parent_pid,), daemon=True, name="parent-watch"
        ).start()

    global np, sp, cholmod
    import numpy
    import scipy.sparse
    from sksparse import cholmod as _cholmod

    np, sp, cholmod = numpy, scipy.sparse, _cholmod
    worker = Worker(args.threads)
    _write_frame(proto_out, {"id": 0, "ok": True, "result": worker.hello()})

    while True:
        msg = _read_frame(proto_in)
        if msg is None:  # the parent closed the pipe
            break
        rid = msg.get("id")
        if msg.get("cmd") == "shutdown":
            _write_frame(proto_out, {"id": rid, "ok": True, "result": {}})
            break
        try:
            reply = {"id": rid, "ok": True, "result": worker.handle(msg)}
        except WorkerFailure as exc:
            reply = {
                "id": rid,
                "ok": False,
                "error": {"message": str(exc), "code": exc.code, "kind": exc.kind, "details": exc.details},
            }
        except MemoryError as exc:
            reply = {
                "id": rid,
                "ok": False,
                "error": {
                    "message": f"out of memory: {exc}",
                    "code": "out_of_memory",
                    "kind": "memory",
                    "details": {},
                },
            }
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the parent
            reply = {
                "id": rid,
                "ok": False,
                "error": {
                    "message": f"{type(exc).__name__}: {exc}",
                    "code": "oracle_worker_error",
                    "kind": "internal",
                    "details": {"traceback": traceback.format_exc()},
                },
            }
        _write_frame(proto_out, reply)
    sys.stderr.flush()
    os._exit(0)  # the OS releases every factor at once; MUMPS teardown is not needed


if __name__ == "__main__":
    sys.exit(main())
