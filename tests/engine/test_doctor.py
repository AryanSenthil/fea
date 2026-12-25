"""fea doctor: the report on this machine, failure paths, timeouts, and comparing two machines."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fea.core.config import settings
from fea.engine import doctor
from fea.engine.doctor import (
    AREAS,
    DoctorCheck,
    DoctorReport,
    ProbeOutcome,
    ProcResult,
    compare,
    run_doctor,
    run_probe,
)


def _is_machine_a(report: DoctorReport) -> bool:
    return "3990X" in str(report.facts.get("machine.cpu", "")) and report.facts.get("gpu.count") == 2


@pytest.fixture(scope="module")
def report() -> DoctorReport:
    return run_doctor()


@pytest.fixture
def fresh_settings():
    """Clear the settings cache before and after a test that changes FEA_* variables."""
    settings.cache_clear()
    yield
    settings.cache_clear()


def _absent() -> set[str]:
    """The checks that must fail here because what they look for is not on this machine: a fresh clone has neither
    CalculiX nor the oracle environment (both are git-ignored), and a machine may have no NVIDIA card."""
    s, absent = settings(), set()
    if not s.ccx_multisolver.is_file():
        absent.add("tools.ccx_multisolver")
    if not s.oracle_python.is_file():
        absent.add("tools.oracle_imports")
    if not (s.oracle_python.is_file() and s.ccx_conda.is_file()):
        absent.add("tools.ccx_conda")
    try:
        if not doctor._nvml_cards()[2]:
            absent.add("gpu.cards")
    except Exception:  # noqa: BLE001 - no NVIDIA driver
        absent.add("gpu.nvml")
    if s.gpu_device is None and not s.gpu_lanes:  # GPU use is switched off: neither is needed
        absent -= {"gpu.cards", "gpu.nvml"}
    return absent


def test_report_covers_every_area_without_failures(report):
    """What is installed passes, and what is not is reported: a failed check for each missing tool, and no other."""
    assert set(report.by_area()) == set(AREAS) - {"deep"}
    absent = _absent()
    fails = {c.name: c.message for c in report.checks if c.status == "fail"}
    assert set(fails) == absent, fails
    assert report.status == "fail" if absent else report.status in ("pass", "warn")
    for c in report.checks:
        if c.status in ("warn", "fail"):
            assert c.hint, f"{c.name} has no hint"
    print("\n" + report.text())


def test_report_json_round_trip(report):
    again = DoctorReport.model_validate_json(report.model_dump_json())
    assert again == report
    assert all(isinstance(c.to_check().name, str) for c in report.checks)


def test_machine_a_facts(report):
    if not _is_machine_a(report):
        pytest.skip("not machine A (3990X with two GPUs)")
    f = report.facts
    assert f["gpu.names"] == ["NVIDIA RTX A6000", "NVIDIA RTX A6000"]
    assert f["gpu.driver"] == "597.06"
    assert f["gpu.display"] == [0]  # the display is on the first card in bus order
    assert f["gpu.compute.drives_display"] is False
    assert f["python.version"] == "3.14.11"
    assert "uv" in report.check("python.interpreter").message
    assert f["machine.physical_cores"] == 64
    assert f["machine.processor_groups"] == [64, 64]
    assert f["machine.volumes"] == ["C:\\"]
    for name in ("tools.ccx_multisolver", "tools.ccx_conda", "tools.oracle_imports", "tools.gmsh", "tools.ocp",
                 "tools.archive.ccx_multisolver", "python.pins", "python.lock"):
        assert report.check(name).status == "pass", report.check(name)


def test_the_facts_of_a_machine_with_one_card_that_drives_the_display(report):
    """The other kind of machine; the test above skips there. Nothing here is particular to one computer."""
    f = report.facts
    if f.get("gpu.count") != 1 or f.get("gpu.display") != [0]:
        pytest.skip("not a machine with one card that also drives the display")
    if settings().gpu_device != 0:
        pytest.skip("the settings of this machine choose no card")
    device = report.check("gpu.compute_device")
    assert device.value == 0 and device.status == "warn" and device.hint  # it works, and Windows may stop a long kernel
    assert f["gpu.compute.drives_display"] is True and len(f["gpu.names"]) == 1 and f["gpu.driver"]
    assert sum(f["machine.processor_groups"]) >= f["machine.physical_cores"] > 0


def test_missing_calculix_is_a_fail_with_a_hint(monkeypatch, tmp_path, fresh_settings):
    monkeypatch.setenv("FEA_CCX_EXE", str(tmp_path / "nowhere" / "ccx.exe"))
    monkeypatch.setenv("FEA_ORACLE_ENV", str(tmp_path / "no-oracle"))
    settings.cache_clear()
    rep = run_doctor(areas=["tools"])
    ccx = rep.check("tools.ccx_multisolver")
    assert ccx.status == "fail"
    assert "nowhere" in ccx.message and "FEA_CCX_EXE" in ccx.hint
    for name in ("tools.oracle_imports", "tools.ccx_conda"):
        assert rep.check(name).status == "fail" and "pixi install" in rep.check(name).hint
    assert rep.status == "fail"


@pytest.mark.gpu
def test_missing_calculix_fails_its_deep_check(monkeypatch, tmp_path, fresh_settings):
    monkeypatch.setenv("FEA_CCX_EXE", str(tmp_path / "nowhere" / "ccx.exe"))
    settings.cache_clear()
    rep = run_doctor(deep=True, areas=["runtime"])
    deep = rep.check("deep.ccx_multisolver")
    assert deep.status == "fail" and "not found" in deep.message and "FEA_CCX_EXE" in deep.hint


def test_compute_device_out_of_range(monkeypatch, fresh_settings):
    monkeypatch.setenv("FEA_GPU_DEVICE", "7")
    settings.cache_clear()
    rep = run_doctor(areas=["gpu"])
    if not rep.facts.get("gpu.count"):
        pytest.skip("no NVIDIA GPU")
    chk = rep.check("gpu.compute_device")
    assert chk.status == "fail" and "gpu_device" in chk.hint


def test_conflicting_device_order_fails(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    rep = run_doctor(areas=["runtime"])
    assert rep.check("runtime.env.CUDA_DEVICE_ORDER").status == "fail"
    assert rep.check("runtime.env.CUDA_VISIBLE_DEVICES").status == "warn"


def _probe(code: str, timeout: float) -> doctor.Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        return ProbeOutcome([DoctorCheck(area="deep", name="deep.test", status="pass", message=str(p))])

    return doctor.Probe(name="deep.test", area="deep", what="the test probe",
                        argv=lambda d: [sys.executable, "-I", "-c", code], evaluate=evaluate, timeout=timeout)


def test_hanging_probe_is_stopped_by_its_timeout():
    t0 = time.perf_counter()
    out = run_probe(_probe("import time; time.sleep(120)", timeout=2.0))
    took = time.perf_counter() - t0
    (chk,) = out.checks
    assert chk.status == "fail" and "did not finish within 2 s" in chk.message
    assert took < 15.0, took


def test_crashing_probe_is_a_failed_check():
    (chk,) = run_probe(_probe("import os; os._exit(7)", timeout=30.0)).checks
    assert chk.status == "fail" and "exit code 7" in chk.message


def test_probe_result_is_read():
    code = "import json; print('noise'); print('FEA_DOCTOR_RESULT ' + json.dumps({'x': 1}))"
    (chk,) = run_probe(_probe(code, timeout=30.0)).checks
    assert chk.status == "pass" and chk.message == "{'x': 1}" and chk.seconds is not None


def test_deep_run_with_a_hanging_check_is_cut_off(monkeypatch):
    monkeypatch.setattr(doctor, "_deep_tasks", lambda ctx: [lambda: run_probe(_probe("import time; time.sleep(120)", 2.0))])
    t0 = time.perf_counter()
    rep = run_doctor(deep=True, areas=["runtime"])
    assert time.perf_counter() - t0 < 20.0
    assert rep.check("deep.test").status == "fail"


@pytest.mark.gpu
@pytest.mark.ccx
def test_deep_checks_pass_on_this_machine():
    if absent := _absent():
        pytest.skip(f"not installed on this machine: {', '.join(sorted(absent))}")
    t0 = time.perf_counter()
    rep = run_doctor(deep=True, areas=["gpu", "tools"])
    took = time.perf_counter() - t0
    deep = rep.by_area()["deep"]
    print("\n" + "\n".join(f"{c.status} {c.name} [{c.seconds:.2f} s] {c.message}" for c in deep), f"\ntotal {took:.1f} s")
    bad = [f"{c.name}: {c.message}" for c in deep if c.status != "pass"]
    assert not bad, bad
    names = {c.name for c in deep}
    assert {"deep.warp.fp64", "deep.warp.fp32", "deep.cupy", "deep.device_order", "deep.cudss.fp64", "deep.cudss.fp32",
            "deep.mumps", "deep.cholmod", "deep.ccx_multisolver", "deep.ccx_conda"} <= names
    assert rep.check("deep.cudss.fp64").value <= doctor.CUDSS_FP64_MAX_RESIDUAL
    assert took < 60.0


def test_progress_and_cancel_hooks():
    events = []
    run_doctor(areas=["machine"], progress=lambda f, m: events.append((f, m)))
    assert events[-1][0] == 1.0 and events[0][0] == 0.0

    class Stop(Exception):
        pass

    def cancel():
        raise Stop

    with pytest.raises(Stop):
        run_doctor(areas=["machine"], check_cancelled=cancel)


def test_unknown_area_is_an_input_error():
    from fea.core.errors import InputError

    with pytest.raises(InputError):
        run_doctor(areas=["kitchen"])


def _fake(**facts) -> DoctorReport:
    base = {
        "machine.host": "A", "machine.physical_cores": 64, "gpu.count": 2, "gpu.driver": "597.06",
        "gpu.compute.name": "NVIDIA RTX A6000", "python.packages": {"numpy": "2.5.5", "scipy": "1.18.1"},
        "tools.ccx_multisolver.sha256": "aa", "lock.uv_lock": "11",
    }
    base.update(facts)
    checks = [DoctorCheck(area="gpu", name="gpu.compute_device", status="pass", message="ok")]
    return DoctorReport(engine_version="0", host=base["machine.host"], created="2026-12-21T00:00:00+00:00", deep=False,
                        status="pass", summary="", seconds=1.0, checks=checks, facts=base)


def test_compare_separates_what_matters_from_what_is_expected():
    a = _fake()
    b = _fake(**{"machine.host": "B", "machine.physical_cores": 32, "gpu.count": 1, "gpu.driver": "621.24",
                 "python.packages": {"numpy": "2.5.5", "scipy": "1.18.0"}, "tools.ccx_multisolver.sha256": "bb"})
    b.checks[0].status = "warn"
    rows = {r["key"]: r for r in compare(a, b)}
    for key in ("gpu.driver", "python.packages.scipy", "tools.ccx_multisolver.sha256", "status:gpu.compute_device"):
        assert rows[key]["kind"] == "matters", key
    for key in ("machine.physical_cores", "gpu.count", "machine.host"):
        assert rows[key]["kind"] == "expected", key
    assert "python.packages.numpy" not in rows and "lock.uv_lock" not in rows
    assert rows["gpu.driver"]["a"] == "597.06" and rows["gpu.driver"]["b"] == "621.24"
    # Works on JSON-loaded reports too, and a report equals itself.
    assert compare(a.model_dump(mode="json"), b.model_dump(mode="json")) == compare(a, b)
    assert compare(a, a) == []


def test_compare_real_report_with_itself(report):
    assert compare(report, report) == []


def test_no_text_names_the_machines_of_the_plan(report):
    """The texts gave the core and card counts of two machines by letter, which are not the machines in use."""
    texts = [c.message + c.expected + c.hint for c in report.checks]
    texts += [*doctor.COMPARE_EXPECTED.values(), *doctor.COMPARE_MATTERS.values()]
    named = [t for t in texts if re.search(r"\b[AB]: \d", t)]
    assert not named, named


def test_the_processor_groups_are_described_as_windows_11_uses_them(report):
    """The text said that a worker sees one group unless its affinity is set (``fea.engine.affinity`` measured otherwise)."""
    check = report.check("machine.processor_groups")
    if check is None or check.value < 2:
        pytest.skip("this machine has one processor group")
    assert "may run on all of them" in check.message and "sees one group" not in check.message


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_the_doctor_reads_machine_toml_with_a_byte_order_mark(tmp_path, encoding):
    """The doctor took such a file for an empty one, so what it expects of this machine was not checked."""
    path = tmp_path / "machine.toml"
    path.write_text("[doctor]\ngpu_count = 2\n", encoding=encoding)
    assert doctor._read_toml(path) == {"doctor": {"gpu_count": 2}}


def test_machine_toml_gpu_device_zero_is_honoured(monkeypatch, tmp_path):
    """``gpu_device = 0`` in machine.toml (the one-GPU machine) reaches the settings and the doctor agrees.

    fea.core.config once dropped a value of 0 as "unset"; the doctor's mismatch check stays as the guard.
    """
    from fea.core.config import project_root

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (tmp_path / "machine.toml").write_text("gpu_device = 0\n", encoding="utf-8")
    monkeypatch.setenv("FEA_ROOT", str(tmp_path))
    monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
    project_root.cache_clear()
    settings.cache_clear()
    try:
        resolved = settings().gpu_device
        rep = run_doctor(areas=["gpu"])
    finally:
        monkeypatch.undo()
        project_root.cache_clear()
        settings.cache_clear()
    assert resolved == 0
    if not rep.facts.get("gpu.count"):
        pytest.skip("no NVIDIA GPU")
    chk = rep.check("gpu.compute_device")
    assert chk.status != "fail" and chk.value == 0, chk
    assert "ignores" not in (chk.hint or "")


def _gpu_check(monkeypatch, found, *, machine=None, cpu_lane=False, **setting) -> DoctorCheck:
    """The first GPU check for these settings; ``found`` is what NVML answers, or the error it raises."""
    def cards():
        if isinstance(found, Exception):
            raise found
        return "610.10", 13050, found, "NVML"

    monkeypatch.setattr(doctor, "_nvml_cards", cards)
    sink = doctor._Sink()
    chosen = SimpleNamespace(**{"gpu_device": None, "gpu_lanes": None, **setting})
    doctor._check_gpus(sink, doctor._Ctx(settings=chosen, tools_lock={}, machine=machine or {}, cpu_lane=cpu_lane))
    return sink.checks[0]


@pytest.mark.parametrize(("found", "name"), [(OSError("no driver"), "gpu.nvml"), ([], "gpu.cards")])
def test_a_machine_that_uses_no_gpu_needs_no_driver_and_no_card(monkeypatch, found, name):
    """``gpu_device = "none"`` is how a machine without a card is set up, and the doctor failed on it."""
    for lanes in (None, ()):
        check = _gpu_check(monkeypatch, found, gpu_lanes=lanes)
        assert (check.name, check.status, check.hint) == (name, "info", "") and "switched off" in check.message
    for asked in ({"gpu_device": 0}, {"gpu_lanes": (0,)}, {"machine": {"doctor": {"gpu_count": 1}}}, {"machine": {"doctor": {"driver": "610.10"}}}):
        check = _gpu_check(monkeypatch, found, **asked)
        assert (check.name, check.status) == (name, "fail") and check.hint, asked


@pytest.mark.parametrize(("found", "name"), [(OSError("no driver"), "gpu.nvml"), ([], "gpu.cards")])
def test_a_cpu_lane_does_not_judge_a_missing_card(monkeypatch, found, name):
    """The worker of a CPU lane has gpu_device "none" whatever the machine is set to: "switched off" would be a guess."""
    check = _gpu_check(monkeypatch, found, cpu_lane=True)
    assert (check.name, check.status) == (name, "warn") and "CPU lane" in check.hint and "switched off" not in check.message
    check = _gpu_check(monkeypatch, found, cpu_lane=True, machine={"gpu_device": "none"})
    assert (check.name, check.status) == (name, "info")  # the owner's own word in machine.toml
    check = _gpu_check(monkeypatch, found, cpu_lane=True, machine={"doctor": {"gpu_count": 1, "driver": "610.10"}})
    assert (check.name, check.status) == (name, "fail")  # what machine.toml expects is missing


def test_a_cpu_lane_says_why_no_card_is_used(monkeypatch, fresh_settings):
    monkeypatch.setenv("FEA_GPU_DEVICE", "none")
    monkeypatch.setenv("FEA_GPU_LANES", "none")
    settings.cache_clear()
    ctx = doctor._Ctx(settings=settings(), tools_lock={}, machine={}, cards=[{"index": 0}])
    assert doctor._deep_gpu_index(ctx)[0] is None and "switched off" in doctor._deep_gpu_index(ctx)[1]
    ctx.cpu_lane = True
    index, why = doctor._deep_gpu_index(ctx)
    assert index is None and "CPU lane" in why and "switched off" not in why


def test_the_lock_of_the_tools_names_no_folder_of_a_machine():
    text = (Path(doctor.__file__).parents[3] / "tools.lock.json").read_text(encoding="utf-8")
    assert not re.search(r"\b[A-Za-z]:[\\/]", text)
    assert set(json.loads(text)["python"]) == {"version", "source"} and "installed_to" not in text


def test_a_program_outside_the_project_folder_is_found_without_the_lock(tmp_path):
    """The lock held one machine's path of pixi.exe; the doctor now says where it found the program itself."""
    lock = {"pixi": {"version": "1", "url": "https://x/pixi.zip", "sha256": "ab" * 32},
            "ccx": {"version": "2", "url": "https://x/ccx.zip", "sha256": "cd" * 32, "unpacked_to": "tools/ccx"}}
    exe = tmp_path / "home" / "pixi.exe"
    pixi, ccx = doctor._archive_checks(tmp_path, lock, {"pixi": exe}).checks
    assert pixi.status == "info" and f"installed copy missing at {exe}" in pixi.message
    assert f"installed copy missing at {tmp_path / 'tools' / 'ccx'}" in ccx.message
    exe.parent.mkdir()
    exe.write_bytes(b"")
    (tmp_path / "tools" / "ccx").mkdir(parents=True)
    pixi, ccx = doctor._archive_checks(tmp_path, lock, {"pixi": exe}).checks
    assert f"installed copy present at {exe}" in pixi.message and "installed copy present" in ccx.message
    (tmp_path / "tools" / "pixi.zip").write_bytes(b"archive")
    lock["pixi"]["sha256"] = hashlib.sha256(b"archive").hexdigest()
    assert doctor._archive_checks(tmp_path, lock, {"pixi": exe}).checks[0].status == "pass"


def test_the_folder_of_uv_is_that_of_the_user_when_no_variable_names_it(monkeypatch, tmp_path):
    ctx = doctor._Ctx(settings=SimpleNamespace(root=tmp_path), tools_lock={}, machine={})

    def checked() -> DoctorCheck:
        sink = doctor._Sink()
        doctor._check_interpreter(sink, ctx)
        return next(c for c in sink.checks if c.name == "python.interpreter")

    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "_base_executable", str(tmp_path / ".local" / "uv" / "python" / "cpython" / "python.exe"))
    assert checked().status == "pass" and "from uv's directory" in checked().message
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / "other"))
    assert checked().status == "warn"
