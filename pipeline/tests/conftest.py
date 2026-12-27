"""Test-wide guards: isolate `config.INPUTS_DIR` and coordinate Mac MPS GPU turns."""
import os

# Parallel workers (pytest-xdist) each get one maths thread; otherwise every worker's
# NumPy/OpenCV grabs all cores and the run gets slower, not faster. Set before they load.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")
    import cv2
    cv2.setNumThreads(1)

import pytest

from sfzmaps import config, gpu


def pytest_configure(config):
    config.addinivalue_line("markers", "mps: the test computes on the Mac's GPU (skipped while a detector has it)")


GPU_BUSY = "the GPU is busy (a detector is training)"


@pytest.fixture(scope="session", autouse=True)
def _gpu_turn_for_the_session():
    """True when the GPU is busy (see the module); holds a shared turn for the session otherwise."""
    import torch
    if not torch.backends.mps.is_available():
        yield False
        return
    turn = gpu.take_turn(exclusive=False, wait=False)
    if turn is not None:
        try:
            yield False
        finally:
            gpu.end_turn(turn)
        return
    yield True


@pytest.fixture(autouse=True)
def _no_gpu_while_a_detector_has_it(request, _gpu_turn_for_the_session):
    if _gpu_turn_for_the_session and request.node.get_closest_marker("mps") is not None:
        pytest.skip(GPU_BUSY)


@pytest.fixture(autouse=True)
def _isolate_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
