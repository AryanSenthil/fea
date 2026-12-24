"""Set-up shared by the engine tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def own_core_claims(monkeypatch):
    """Keep the core marks of this test run to itself.

    A pinned job marks its processors for every engine on the machine (``fea.engine.affinity.claim_cores``). Other
    test runs and real engines pin jobs on this machine at the same time, and a test that expects a job on its
    lane's cores must not depend on what they hold; nor should a test push a real job off its cores.
    """
    from fea.engine import affinity

    monkeypatch.setattr(affinity, "CORE_CLAIM_NAME", f"Local\\fea-test-{os.getpid()}-group{{group}}-cpu{{cpu}}", raising=False)
