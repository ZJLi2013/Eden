"""Tests for ``eden.extensions.retargeting.flashdexretarget.clips``: the worker processes of the CPU steps."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

from eden.extensions.retargeting.flashdexretarget import clips as C


def _worker_thread_counts():
    for name in C.THREAD_VARS:
        os.environ.pop(name, None)
    with C.worker_pool(1) as ex:
        counts = {name: ex.submit(os.getenv, name).result() for name in C.THREAD_VARS}
    return counts, {name: os.environ[name] for name in C.THREAD_VARS if name in os.environ}


def test_a_worker_runs_one_blas_thread_and_the_callers_environment_is_left_as_it_was():
    # A forkserver keeps its startup environment. Spawn a fresh caller so earlier tests cannot supply its server.
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as caller:
        counts, remaining = caller.submit(_worker_thread_counts).result()
    assert counts == dict.fromkeys(C.THREAD_VARS, "1")
    assert remaining == {}


def test_a_thread_count_the_caller_set_is_kept(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with C.single_threaded_workers():
        assert os.environ["OMP_NUM_THREADS"] == "4" and os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "4" and "MKL_NUM_THREADS" not in os.environ
