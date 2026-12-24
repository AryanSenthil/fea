import time

import numpy as np
import pytest
from pydantic import BaseModel

from fea.core.testing import BOX_FACES, box_mesh
from fea.engine.api import Engine
from fea.engine.local import LocalEngine
from fea.engine.registry import command
from fea.fem.elemgeom import tet_geometry, tri_geometry
from fea.fem.shape import tet_rule, tri_rule_degree


def test_element_geometry():
    mesh = box_mesh((2.0, 1.0, 0.5), (3, 2, 2))
    dN_dx, wdet, xq = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(4))
    assert wdet.sum() == pytest.approx(1.0)
    # gradient of the interpolated field x + 2y - 3z is (1, 2, -3) everywhere
    field = mesh.nodes @ np.array([1.0, 2.0, -3.0])
    grad = np.einsum("eqai,ea->eqi", dN_dx, field[mesh.tets])
    assert np.allclose(grad, [1.0, 2.0, -3.0])
    idx = mesh.face_tris(BOX_FACES["z1"])
    N, wdA, normal, _ = tri_geometry(mesh.nodes, mesh.tris[idx], *tri_rule_degree(4))
    assert wdA.sum() == pytest.approx(2.0) and np.allclose(normal, [0, 0, 1])


class _SleepIn(BaseModel):
    seconds: float = 0.2


class _SleepOut(BaseModel):
    slept: float


@command("test.sleep", summary="Sleep, reporting progress", input=_SleepIn, output=_SleepOut, long_running=True)
def _sleep(ctx, args):
    for i in range(10):
        ctx.check_cancelled()
        ctx.progress((i + 1) / 10, f"step {i + 1}")
        time.sleep(args.seconds / 10)
    return _SleepOut(slept=args.seconds)


def test_local_engine(workspace):
    engine = LocalEngine(workspace)
    assert isinstance(engine, Engine)
    job = engine.submit("test.sleep", {"seconds": 0.1}, idempotency_key="k")
    assert engine.submit("test.sleep", {"seconds": 0.1}, idempotency_key="k").id == job.id
    done = engine.wait(job.id, timeout=5)
    assert done.state == "succeeded" and done.result == {"slept": 0.1} and len(engine.events(job.id)) >= 12
    slow = engine.submit("test.sleep", {"seconds": 5})
    time.sleep(0.2)
    engine.cancel(slow.id)
    assert engine.wait(slow.id, timeout=5).state == "cancelled"
    assert engine.call("test.sleep", {"seconds": 0.01}).slept == 0.01
    engine.close()
