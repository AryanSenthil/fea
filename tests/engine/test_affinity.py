"""Processor groups and lanes with real processes: topology, lane plans, pinning seen from inside and outside."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows processor groups")

if sys.platform == "win32":
    import psutil

    from fea.core.errors import InputError, NotSupportedError
    from fea.engine import affinity
    from fea.engine.affinity import Lane, ProcessExitedError
    from fea.engine.winjob import JobObject, spawn_in_job

PY = sys.executable
#: A processor counts as busy above this utilisation (percent) while a pinned thread spins on it.
BUSY_PERCENT = 70.0
#: A lane with n spinning threads must show at least this fraction of n processors' worth of load.
LANE_LOAD_FRACTION = 0.7

# Reports, from inside, what the process may use, while `n` GIL-free threads (sha256 over 1 MiB)
# spin for `s` seconds and record every processor they ran on.
REPORT = r"""
import ctypes, hashlib, json, sys, threading, time
import psutil
n, s = int(sys.argv[1]), float(sys.argv[2])
k = ctypes.WinDLL("kernel32")
k.GetCurrentProcess.restype = ctypes.c_void_p
k.GetProcessGroupAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]
class PN(ctypes.Structure):
    _fields_ = [("Group", ctypes.c_uint16), ("Number", ctypes.c_ubyte), ("Reserved", ctypes.c_ubyte)]
k.GetCurrentProcessorNumberEx.argtypes = [ctypes.POINTER(PN)]
k.GetCurrentProcessorNumberEx.restype = None
seen, lock, buf = set(), threading.Lock(), b"x" * (1 << 20)
def burn():
    local, pn, end = set(), PN(), time.perf_counter() + s
    while time.perf_counter() < end:
        hashlib.sha256(buf).digest()
        k.GetCurrentProcessorNumberEx(ctypes.byref(pn))
        local.add((pn.Group, pn.Number))
    with lock:
        seen.update(local)
ts = [threading.Thread(target=burn) for _ in range(n)]
[t.start() for t in ts]
[t.join() for t in ts]
count, arr = ctypes.c_uint16(8), (ctypes.c_uint16 * 8)()
k.GetProcessGroupAffinity(k.GetCurrentProcess(), ctypes.byref(count), arr)
print(json.dumps({"psutil_affinity": psutil.Process().cpu_affinity(), "groups": list(arr[: count.value]), "seen": sorted(seen)}))
"""


def _cores() -> int:
    return affinity.topology()["physical_cores"]


def _run_on_lanes(lanes: list[Lane], threads: int, seconds: float, sample: float = 0.0):
    """Start one REPORT child per lane at once; optionally sample per-CPU load in the middle."""
    util: list[list[float]] = []
    with JobObject() as job:
        procs = [
            spawn_in_job([PY, "-c", REPORT, str(threads), str(seconds)], job, lane=lane, stdout=subprocess.PIPE, text=True)
            for lane in lanes
        ]
        if sample:
            time.sleep(max(0.0, (seconds - sample) / 2 + 0.3))
            util.append(affinity.per_cpu_percent(sample))
        outside = [affinity.current_affinity(p.pid) for p in procs]
        reports = [json.loads(p.communicate(timeout=120)[0]) for p in procs]
    return reports, outside, (util[0] if util else None)


def test_topology_matches_the_os():
    t = affinity.topology()
    assert t["logical_processors"] == psutil.cpu_count(logical=True)
    assert t["physical_cores"] == psutil.cpu_count(logical=False)
    groups = affinity.processor_groups()
    assert sum(g.active_processors for g in groups) == t["logical_processors"]
    assert all(g.active_processors <= 64 for g in groups)
    every = sorted(c for core in t["cores"] for c in core["cpus"])
    assert every == list(range(t["logical_processors"]))  # each processor in exactly one core
    assert sorted(c for n in t["numa_nodes"] for c in n["cpus"]) == every
    for core in t["cores"]:  # a core never spans groups
        first = groups[core["group"]].first_cpu
        assert all(first <= c < first + groups[core["group"]].active_processors for c in core["cpus"])
    if t["smt"]:
        assert all(len(s) == 2 for s in t["smt_siblings"])
    if t["logical_processors"] > 64:
        assert len(groups) >= 2


def test_plan_lanes_4x16_whole_cores_spread_over_groups():
    if _cores() < 64:
        pytest.skip("needs 64 physical cores")
    lanes = affinity.plan_lanes(4, 16)
    t = affinity.topology()
    core_cpus = {c["index"]: set(c["cpus"]) for c in t["cores"]}
    seen_cpus: set[int] = set()
    seen_cores: set[int] = set()
    for lane in lanes:
        assert len(lane.cpus) == 16 == lane.threads
        assert len(lane.cores) == 16
        assert not seen_cpus & set(lane.cpus) and not seen_cores & set(lane.cores)
        seen_cpus |= set(lane.cpus)
        seen_cores |= set(lane.cores)
        for cpu in lane.cpus:  # one processor per owned core
            assert sum(cpu in core_cpus[c] for c in lane.cores) == 1
        assert lane.name == f"cpu-{lane.index}"
    groups = [lane.group for lane in lanes]
    n_groups = len(affinity.processor_groups())
    assert len(set(groups)) == min(n_groups, 4)
    counts = [groups.count(g) for g in set(groups)]
    assert max(counts) - min(counts) <= 1


def test_plan_lanes_smt_uses_both_siblings():
    lanes = affinity.plan_lanes(2, 8, smt=True)
    t = affinity.topology()
    width = max(len(c["cpus"]) for c in t["cores"])
    for lane in lanes:
        assert len(lane.cpus) == 8 and len(lane.cores) == 8 // width


def test_plan_lanes_rejects_impossible_plans():
    with pytest.raises(InputError):
        affinity.plan_lanes(0, 4)
    with pytest.raises(InputError):
        affinity.plan_lanes(_cores() + 1, 1)
    biggest_group = max(g.physical_cores for g in affinity.processor_groups())
    if len(affinity.processor_groups()) > 1:
        with pytest.raises(InputError):  # a lane may not span groups
            affinity.plan_lanes(1, biggest_group + 1)


def _settings(monkeypatch, **values):
    """Stand-in for ``fea.core.config.settings()``: the lane plan reads its numbers there, not in the environment."""
    import types

    base = {"cpu_threads": 16, "lane_threads": None, "cpu_lanes": None}
    monkeypatch.setattr("fea.core.config.settings", lambda: types.SimpleNamespace(**{**base, **values}))


def test_default_lane_plan_rule_and_settings(monkeypatch):
    _settings(monkeypatch)
    lanes = affinity.default_lane_plan()
    cores = _cores()
    threads = min(16, max(g.physical_cores for g in affinity.processor_groups()))
    expect = max(1, min(sum(g.physical_cores // threads for g in affinity.processor_groups()), affinity.MAX_CPU_LANES))
    assert len(lanes) <= expect and all(lane.threads == threads for lane in lanes)
    if cores == 64 and psutil.virtual_memory().total > 100 * 2**30:
        assert len(lanes) == 4  # machine A: 4 x 16
    assert all(lane.memory_bytes and lane.memory_bytes >= affinity.MIN_LANE_MEMORY_BYTES for lane in lanes)
    _settings(monkeypatch, cpu_lanes=2, lane_threads=8)  # machine.toml or FEA_CPU_LANES / FEA_LANE_THREADS, through settings()
    lanes = affinity.default_lane_plan()
    assert len(lanes) == 2 and all(lane.threads == 8 for lane in lanes)
    monkeypatch.setenv("FEA_CPU_LANES", "1")  # the plan itself reads no environment variable
    assert len(affinity.default_lane_plan()) == 2
    assert len(affinity.default_lane_plan(n_lanes=1, threads_per_lane=4)) == 1


def test_each_lane_child_sees_exactly_its_lane():
    """Four children on four lanes at once: inside, psutil and GetProcessGroupAffinity report the lane."""
    lanes = affinity.plan_lanes(min(4, _cores() // 4), min(16, _cores() // 4))
    reports, outside, _ = _run_on_lanes(lanes, threads=2, seconds=1.0)
    for lane, rep, out in zip(lanes, reports, outside, strict=True):
        assert rep["groups"] == [lane.group], lane.name
        assert rep["psutil_affinity"] == lane.group_cpus, lane.name  # psutil is group-relative
        ran_on = {affinity.processor_groups()[g].first_cpu + n for g, n in rep["seen"]}
        assert ran_on <= set(lane.cpus), (lane.name, sorted(ran_on - set(lane.cpus)))
        assert out["group"] == lane.group and out["cpus"] == lane.cpus and out["lane"] == lane.name


def _busy_lanes_check(threads: int):
    lanes = affinity.plan_lanes(4, 16)
    reports, _outside, util = _run_on_lanes(lanes, threads=threads, seconds=3.0, sample=1.5)
    t = affinity.topology()
    core_cpus = {c["index"]: c["cpus"] for c in t["cores"]}
    ran = []
    for lane, rep in zip(lanes, reports, strict=True):
        cpus = {affinity.processor_groups()[g].first_cpu + n for g, n in rep["seen"]}
        assert cpus <= set(lane.cpus), lane.name
        ran.append(cpus)
        load = sum(util[c] for c in lane.cpus) / 100.0  # processors' worth of work inside the lane
        siblings = [c for core in lane.cores for c in core_cpus[core] if c not in lane.cpus]
        sib_load = sum(util[c] for c in siblings) / 100.0
        print(f"{lane.name}: {threads} spinning threads -> {load:.1f} processors busy inside the lane "
              f"({len(lane.cpus)} processors), {sib_load:.1f} on its cores' idle siblings, ran on {len(cpus)} processors")
        assert load >= LANE_LOAD_FRACTION * threads, (lane.name, [round(util[c]) for c in lane.cpus])
    for i in range(len(ran)):  # no two lanes ran on the same processor, or on siblings of one core
        for j in range(i + 1, len(ran)):
            assert not ran[i] & ran[j]
            assert not set(lanes[i].cores) & set(lanes[j].cores)


def test_four_busy_lanes_do_not_share_cores():
    """4 lanes x 4 spinning threads (16 threads, about 3 s): every thread stays on its lane's cores."""
    if _cores() < 64:
        pytest.skip("needs 64 physical cores")
    _busy_lanes_check(threads=4)


@pytest.mark.slow
def test_four_full_lanes_do_not_share_cores():
    """4 lanes x 16 spinning threads (64 threads, about 3 s): the full machine-A plan under load."""
    if _cores() < 64:
        pytest.skip("needs 64 physical cores")
    _busy_lanes_check(threads=16)


def test_mask_with_bit_63_survives_ctypes():
    """Processor 63 of the last group needs the top bit of a 64-bit mask (the truncation trap)."""
    groups = affinity.processor_groups()
    g = groups[-1]
    top = g.active_mask.bit_length() - 1
    lane = Lane(90, g.index, 1 << top, (), None, 1, first_cpu=g.first_cpu)
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", "import time; time.sleep(30)"], job, lane=lane)
        out = affinity.current_affinity(p.pid)
        job.terminate()
    assert out["cpus"] == [g.first_cpu + top]
    assert int(out["mask"], 16) == 1 << top


def test_apply_lane_to_a_running_process_and_move_it():
    lanes = affinity.plan_lanes(2, 4)
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", "import time; time.sleep(30)"], job)
        affinity.apply_lane(p.pid, lanes[0])
        assert affinity.current_affinity(p.pid)["cpus"] == lanes[0].cpus
        affinity.apply_lane(p.pid, lanes[1])
        out = affinity.current_affinity(p.pid, threads=True)
        job.terminate()
    assert out["cpus"] == lanes[1].cpus and out["group"] == lanes[1].group and out["lane"] == lanes[1].name
    assert out["threads"] and all(th["group"] == lanes[1].group and int(th["mask"], 16) == lanes[1].mask for th in out["threads"])


def test_unpinned_process_spans_all_groups():
    """Windows 11 default: without a lane, a process's threads may be in every group."""
    if len(affinity.processor_groups()) < 2:
        pytest.skip("single processor group")
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", REPORT, "4", "0.3"], job, stdout=subprocess.PIPE, text=True)
        rep = json.loads(p.communicate(timeout=60)[0])
    assert rep["groups"] == list(range(len(affinity.processor_groups())))


def test_apply_lane_to_exited_process():
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait(timeout=30)
    lane = affinity.plan_lanes(1, 2)[0]
    with pytest.raises(ProcessExitedError):
        affinity.apply_lane(p.pid, lane)
    with pytest.raises(ProcessExitedError):
        affinity.current_affinity(0xFFFFFFF0)


def test_per_cpu_percent_sees_a_pinned_spinner_in_the_last_group():
    g = affinity.processor_groups()[-1]
    number = g.active_mask.bit_length() - 2
    lane = Lane(91, g.index, 1 << number, (), None, 1, first_cpu=g.first_cpu)
    spin = "import time\nt = time.perf_counter() + 2.5\nwhile time.perf_counter() < t: pass\n"
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", spin], job, lane=lane)
        time.sleep(0.6)
        util = affinity.per_cpu_percent(1.0)
        p.wait(timeout=30)
    assert len(util) == psutil.cpu_count()
    assert util[g.first_cpu + number] > BUSY_PERCENT


def test_lane_jobs_are_released_after_exit():
    lane = affinity.plan_lanes(1, 2)[0]
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", "pass"], job, lane=lane)
        p.wait(timeout=30)
    threading.Event().wait(0.1)
    other = affinity.plan_lanes(1, 2)[0]
    with JobObject() as job:  # the next apply_lane prunes entries of exited processes
        q = spawn_in_job([PY, "-c", "pass"], job, lane=other)
        assert p.pid not in affinity._lane_jobs or p.pid == q.pid
        q.wait(timeout=30)


def test_non_windows_raises_not_supported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for call in (
        affinity.processor_groups,
        affinity.topology,
        lambda: affinity.plan_lanes(1, 1),
        affinity.default_lane_plan,
        lambda: affinity.current_affinity(1),
        lambda: affinity.per_cpu_percent(0.0),
        lambda: affinity.apply_lane(1, Lane(0, 0, 1, (0,), 0, 1)),
    ):
        with pytest.raises(NotSupportedError):
            call()
