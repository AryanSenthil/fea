"""An engine process for the service tests to kill or inspect (no tests in this file).

    python test_service_host.py hold <workspace> <job_object|psutil>   start a job that has a child, then wait to be killed
                                                                       (or for stdin to close: the test process died)
    python test_service_host.py light <workspace>                      start the default engine and report what it loaded

Each prints one line of JSON on stdout.
"""

import json
import os
import sys
import time

#: Packages the engine process must never load (the same list as ``fea.engine.service.HEAVY_PACKAGES``).
HEAVY = ("warp", "cupy", "vtk", "vtkmodules", "pyvista", "OCP", "gmsh", "nvmath")


def _hold(workspace: str, mode: str) -> None:
    if mode == "psutil":  # run without the Windows helpers: importing them now raises ImportError
        sys.modules["fea.engine.winjob"] = None  # type: ignore[assignment]
        sys.modules["fea.engine.affinity"] = None  # type: ignore[assignment]
    import test_worker_commands as commands

    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    engine = EngineService(workspace, lanes=make_lanes(2, 1, pin=False), load_commands=False).start()
    job = engine.submit("etest.spawn_child", {"seconds": 300}, idempotency_key="held")
    queued = [engine.submit("etest.sleep", {"seconds": 300}).id for _ in range(2)]  # one runs, one waits for a lane
    commands.wait_for_progress(engine, job.id)
    commands.wait_for_progress(engine, queued[0])
    sys.stdout.write(json.dumps({"engine_pid": os.getpid(), "job": job.id, "others": queued}) + "\n")
    sys.stdout.flush()
    sys.stdin.read()  # the test kills this process long before; stdin is a pipe from the test
    os._exit(1)  # the test process itself is gone (a timed-out run): leave the same hard way, and the workers with it


def _light(workspace: str) -> None:
    t0 = time.perf_counter()
    from fea.engine.service import EngineService

    t1 = time.perf_counter()
    engine = EngineService(workspace).start()  # default lanes, every command module loaded
    t2 = time.perf_counter()
    from fea.engine.registry import REGISTRY

    report = {
        "import_seconds": round(t1 - t0, 3),
        "start_seconds": round(t2 - t1, 3),
        "heavy": sorted({name.split(".")[0] for name in sys.modules} & set(HEAVY)),
        "numerics": sorted({name.split(".")[0] for name in sys.modules} & {"numpy", "scipy", "pint", "h5py"}),
        "modules": len(sys.modules),
        "commands": len(REGISTRY),
        "lanes": [lane.name for lane in engine.lanes],
    }
    engine.stop()
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    {"hold": _hold, "light": _light}[sys.argv[1]](*sys.argv[2:])
