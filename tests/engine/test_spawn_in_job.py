"""``spawn_in_job`` against ``subprocess.Popen``: what the child receives, what it inherits, and how a start fails.

``_JobPopen`` makes the call that creates the process itself, so everything that call carries is held here against the
original: the command line as the child reads it, the environment, the folder, the standard handles, the flags.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")

if sys.platform == "win32":
    import msvcrt

    import psutil

    from fea.core.errors import FeaError, NotSupportedError
    from fea.engine import affinity, winjob
    from fea.engine.winjob import JobObject, spawn_in_job

PY = sys.executable
PIPES = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
SHOW = "import json, sys; print(json.dumps({}))"


@pytest.fixture
def job():
    with JobObject() as made:
        yield made


def _both(job, args, **options):
    """What a child prints when ``spawn_in_job`` starts it, and when ``Popen`` does."""
    out = []
    for start in (lambda: spawn_in_job(args, job, stdout=subprocess.PIPE, **options), lambda: subprocess.Popen(args, stdout=subprocess.PIPE, **options)):
        proc = start()
        said, _ = proc.communicate(timeout=60)
        assert proc.returncode == 0
        out.append(json.loads(said))
    return out


HARD_ARGS = [
    "plain", "two words", "", " ", "tab\there", 'a "quoted" word', '"', '""', "back\\slash", "ends with one\\", "ends with two\\\\",
    '\\"', 'one\\"two', 'three\\\\\\"four', "C:\\Program Files\\x\\", "%PATH%", "a^b&c|d<e>f", "it's", "new\nline",
    "\u00fcml\u00e4ut", "\u65e5\u672c", "\U0001f600",
]


def test_the_child_receives_the_arguments_that_were_given(job):
    ours, popen = _both(job, [PY, "-c", SHOW.format("sys.argv[1:]"), *HARD_ARGS])
    assert ours == HARD_ARGS == popen


def test_a_command_line_given_as_text_is_passed_as_it_is(job):
    line = subprocess.list2cmdline([PY, "-c", SHOW.format("sys.argv[1:]")]) + ' a  "b c"  d\\ "e\\\\"'
    ours, popen = _both(job, line)
    assert ours == popen == ["a", "b c", "d\\", "e\\"]


def test_the_environment_is_the_one_given_or_the_own_one(job, monkeypatch):
    show = [PY, "-c", "import json, os; print(json.dumps(dict(os.environ)))"]
    monkeypatch.setenv("FEA_TEST_INHERITED", "yes")
    ours, popen = _both(job, show)
    assert ours == popen and ours["FEA_TEST_INHERITED"] == "yes"
    base = {"SYSTEMROOT": os.environ["SYSTEMROOT"]}
    given = {**base, "FEA_EMPTY": "", "FEA_SIGNS": "a=b;c \u00fc \U0001f600", "zeta": "1", "Alpha": "2", "fea_twice": "first", "FEA_TWICE": "last"}
    ours, popen = _both(job, show, env=given)
    assert ours == popen and ours["FEA_TWICE"] == "last" and ours["FEA_SIGNS"] == given["FEA_SIGNS"]
    assert "FEA_TEST_INHERITED" not in ours


@pytest.mark.parametrize("env", [{"A=B": "x"}, {"": "x"}, {"A": "x\0y"}, {"A\0": "x"}, {"A": 1}])
def test_an_impossible_environment_is_refused_as_popen_refuses_it(job, env):
    with pytest.raises((ValueError, TypeError, OSError)) as popen:
        subprocess.Popen([PY, "-c", "pass"], env=env)
    with pytest.raises(popen.type):
        spawn_in_job([PY, "-c", "pass"], job, env=env)
    assert job.stats()["total_processes"] == 0


def test_the_folder_of_the_child(job, tmp_path):
    folder = tmp_path / "a folder \u00fc"
    folder.mkdir()
    show = [PY, "-c", "import json, os; print(json.dumps(os.getcwd()))"]
    assert os.path.samefile(_both(job, show, cwd=folder)[0], folder) and _both(job, show)[0] == os.getcwd()


@pytest.mark.parametrize("bad", ["no program", "no folder", "a folder as the program", "no program file", "zero in an argument", "too long"])
def test_a_start_that_fails_raises_what_popen_raises_and_leaves_no_handle_and_no_process(job, bad, tmp_path):
    text = tmp_path / "text.txt"
    text.write_text("no program", encoding="ascii")
    args, options = {
        "no program": (["fea-no-such-program.exe"], {}), "no folder": ([PY], {"cwd": tmp_path / "nowhere"}), "a folder as the program": ([str(tmp_path)], {}),
        "no program file": ([str(text)], {}), "zero in an argument": ([PY, "a\0b"], {}), "too long": ([PY, "x" * 40_000], {}),
    }[bad]
    with pytest.raises((OSError, ValueError)) as popen:
        subprocess.Popen(args, **options)
    with pytest.raises(popen.type) as ours:
        spawn_in_job(args, job, **options, **PIPES)
    assert str(ours.value) == str(popen.value) and getattr(ours.value, "winerror", None) == getattr(popen.value, "winerror", None)
    assert job.pids() == []
    before = psutil.Process().num_handles()
    for _ in range(20):
        with pytest.raises(popen.type):
            spawn_in_job(args, job, **options, **PIPES)
    assert psutil.Process().num_handles() - before < 10  # one left handle per start would be 20


def test_a_start_keeps_no_handle(job):
    def start():
        proc = spawn_in_job([os.environ["COMSPEC"], "/c", "exit 0"], job, **PIPES)
        proc.communicate(timeout=60)
        assert proc.returncode == 0

    start()
    before = psutil.Process().num_handles()
    for _ in range(20):
        start()
    assert psutil.Process().num_handles() - before < 10


def test_the_child_inherits_its_standard_handles_and_no_other(job, tmp_path):
    """An inheritable handle of this process, such as another child's pipe, must not reach the child."""
    ask = (
        "import ctypes, json, sys\n"
        "k = ctypes.WinDLL('kernel32'); k.GetFinalPathNameByHandleW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]\n"
        "b = ctypes.create_unicode_buffer(1000)\n"
        "print(json.dumps(b.value if k.GetFinalPathNameByHandleW(int(sys.argv[1]), b, 1000, 0) else None))\n"
    )
    with open(tmp_path / "secret.txt", "w", encoding="ascii") as secret:
        handle = msvcrt.get_osfhandle(secret.fileno())
        os.set_handle_inheritable(handle, True)
        # the interpreter itself: the launcher of a virtual environment starts it with everything inheritable that it has
        args = [getattr(sys, "_base_executable", PY), "-I", "-c", ask, str(handle)]
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, close_fds=False)
        assert "secret.txt" in (json.loads(proc.communicate(timeout=60)[0]) or "")  # the question can be answered with yes
        proc = spawn_in_job(args, job, stdout=subprocess.PIPE)
        assert "secret.txt" not in (json.loads(proc.communicate(timeout=60)[0]) or "")


def test_the_streams_go_where_they_are_sent(job, tmp_path):
    talk = [PY, "-c", "import sys; sys.stdout.write(sys.stdin.read().upper()); sys.stdout.flush(); sys.stderr.write('trouble')"]
    proc = spawn_in_job(talk, job, **PIPES, text=True, encoding="utf-8")
    assert proc.communicate("in", timeout=60) == ("IN", "trouble") and proc.returncode == 0
    with open(tmp_path / "log.txt", "wb") as log:  # one file for both, as CalculiX and the tier runner are started
        assert spawn_in_job(talk, job, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).wait(timeout=60) == 0
    assert (tmp_path / "log.txt").read_bytes() == b"trouble"
    proc = spawn_in_job(talk, job, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.communicate(timeout=60) == (b"", None)


def test_the_child_is_in_the_job_and_suspended_when_the_call_that_creates_it_returns(job, monkeypatch):
    k32 = affinity._kernel32()
    create, seen = k32.CreateProcessW, {}

    def watch(*args):
        ok = create(*args)
        made = args[-1]._obj
        result = ctypes.c_int(0)
        assert k32.IsProcessInJob(made.hProcess, job.handle, ctypes.byref(result))
        seen.update(member=bool(result.value), flags=args[5], status=psutil.Process(made.dwProcessId).status())
        return ok

    monkeypatch.setattr(k32, "CreateProcessW", watch)
    lane = affinity.plan_lanes(1, 2)[0]
    proc = spawn_in_job([PY, "-c", "import time; time.sleep(60)"], job, lane=lane, creationflags=subprocess.CREATE_NO_WINDOW)
    assert seen["member"] and seen["status"] == psutil.STATUS_STOPPED
    wanted = winjob.CREATE_SUSPENDED | winjob.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    assert seen["flags"] & wanted == wanted
    where = affinity.current_affinity(proc.pid)
    assert where["group"] == lane.group and int(where["mask"], 16) == lane.mask and psutil.Process(proc.pid).status() == psutil.STATUS_RUNNING
    assert job.terminate() and proc.wait(timeout=10) == 1


def test_options_that_would_change_what_the_child_gets_are_refused(job):
    for option in ({"shell": True}, {"close_fds": False}, {"startupinfo": subprocess.STARTUPINFO()}, {"pass_fds": (3,)}):
        with pytest.raises(NotSupportedError) as refused:
            spawn_in_job([PY, "-c", "pass"], job, **option)
        assert refused.value.code == "spawn_option_not_supported" and next(iter(option)) in refused.value.message and refused.value.hint
    assert job.stats()["total_processes"] == 0


REFUSED = """
import json, os, sys
from fea.core.errors import FeaError
from fea.engine.winjob import JobObject, spawn_in_job
sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
theirs, mine = JobObject(), JobObject()
spawn_in_job(sleep, theirs)  # a process that is not in the job this process joins now
mine.assign(os.getpid())
try:
    spawn_in_job(sleep, theirs)
    said = "started"
except FeaError as exc:
    said = exc.code
children = len(theirs.pids())
try:
    spawn_in_job([os.path.dirname(sys.executable)], JobObject())
except PermissionError as exc:
    said += f" {exc.winerror}"
print(json.dumps([said, children, len(theirs.pids())]), flush=True)
"""


def test_a_job_that_takes_no_process_from_here_is_told_from_a_program_that_may_not_be_started():
    """Windows says "access denied" to both; CalculiX falls back to a start without a job on the first one only."""
    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.dirname(winjob.__file__)))}
    out = subprocess.run([PY, "-c", REFUSED], capture_output=True, text=True, timeout=120, env=env)
    assert out.stdout, out.stderr
    said, before, after = json.loads(out.stdout)
    assert said == "job_assign_failed 5" and before == after


def test_many_threads_can_start_processes_in_one_job(job):
    out: dict[int, str] = {}

    def start(i: int) -> None:
        proc = spawn_in_job([os.environ["COMSPEC"], "/c", f"echo {i}"], job, stdout=subprocess.PIPE, text=True)
        out[i] = proc.communicate(timeout=60)[0].strip()

    threads = [threading.Thread(target=start, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    assert out == {i: str(i) for i in range(12)}


def test_a_closed_job_starts_nothing():
    made = JobObject()
    made.close()
    with pytest.raises(FeaError) as closed:
        spawn_in_job([PY, "-c", "pass"], made, **PIPES)
    assert closed.value.code == "job_closed"
