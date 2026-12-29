"""Bound launches: a quadrants kernel tied to one argument tuple, launched with no Python dispatch.

A quadrants call does its own work on the host before the driver sees the launch. On the RTX 3080 that is 8 to 14
microseconds for one of the NeDO step's kernels even when quadrants caches the launch context, against about 3.7 for
the driver's part (the argument buffer's copy to the device and ``cuGraphLaunch``, task S2.10). The host work is the
template lookup over every argument, the hash of the arguments and the copy of the cached context, and Genesis' launch
tracker. A step makes 33 such calls. :class:`NedoBoundLaunch` lets quadrants make the first call with an argument
tuple, keeps the compiled kernel and the launch context that call built, and hands both straight to the program for
every later call.

The binding is explicit:

- The arguments are given once and change only through :meth:`NedoBoundLaunch.rebind`, which drops the kept
  contexts. The arrays' contents may change freely between calls: a context holds the arrays, not their values. This
  covers ``NedoOptimizer.notify_flags_changed``, which writes arrays only.
- A context is kept per fast-math setting (``self_contact.without_fast_math`` toggles it), and each call launches
  the context of the setting current at the call, as quadrants would. Quadrants 1.4.0 does not key its compiled
  kernels on the setting: a kernel compiles once, with the setting of its first call, and every later call launches
  that variant whatever the setting. The contexts of both settings then hold the same kernel; they would hold one
  each under a quadrants that compiles per setting.
- A context belongs to the program that compiled it; a call after quadrants was initialized again goes through
  quadrants again.
- :meth:`NedoBoundLaunch.invalidate` drops the kept contexts, so the next call goes through quadrants again. Call it
  when something else a context depends on changes.

Only kernels with no return value and no ``print`` can be bound: quadrants reads a result back after the launch, which
a bound launch would skip.

The launches skip Genesis' launch tracker only where the tracker would record nothing: inside a scene step, where the
simulator suspends it (``untracked_launches``) and commits the solvers' writes once per substep, or with no tracker
installed. A suspended tracker that refreshes derived arrays before a launch reads them would still refresh them; the
NeDO step's kernels read no derived array, so a bound launch may skip that. Anywhere else, the call goes through
quadrants so that its writes are recorded.

This uses quadrants internals, which :func:`check_bound_launch_support` checks at build: ``PyQuadrants._prog`` (which
holds the program the launch goes to), ``Program.launch_kernel(compiled, context)``, a kernel's ``_primal`` and its
``return_type`` and ``has_print``. ``NedoOptions(bound_launches=False)`` turns bound launches off.
"""

import weakref
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import genesis as gs
import quadrants as qd
from genesis.engine import state_change
from quadrants.lang import impl

#: How to turn bound launches off, quoted by every refusal.
_FIX = (
    "Fix: NedoOptions(bound_launches=False) launches the NeDO step's kernels through quadrants' own call, with the "
    "same results and about 9 us more host time per call on an RTX 3080."
)


def _quadrants_version() -> str:
    return getattr(qd, "__version_str__", None) or ".".join(map(str, getattr(qd, "__version__", ("unknown",))))


def check_bound_launch_support() -> None:
    """Raise unless the quadrants internals bound launches use are there, naming the quadrants version and the option
    that turns bound launches off.
    """
    missing = []
    runtime = impl.get_runtime()
    if not hasattr(runtime, "_prog"):
        missing.append("PyQuadrants._prog")
    else:
        prog = runtime.prog
        if not callable(getattr(prog, "launch_kernel", None)):
            missing.append("Program.launch_kernel")
    if not hasattr(impl.current_cfg(), "fast_math"):
        missing.append("CompileConfig.fast_math")
    if not hasattr(state_change, "_LAUNCH_TRACKER") or not hasattr(state_change._LAUNCH_TRACKER, "is_suspended"):
        missing.append("genesis.engine.state_change._LAUNCH_TRACKER.is_suspended")
    if missing:
        gs.raise_exception(
            f"NeDO's bound launches use quadrants and Genesis internals that are missing here (quadrants "
            f"{_quadrants_version()}): {', '.join(missing)}. They were written against quadrants 1.4.0.\n{_FIX}"
        )


class _CapturingProgram:
    """Stands in for the program during one call: forwards everything, and keeps what the call launched."""

    def __init__(self, program: Any):
        self._program = program
        self.launched: list[tuple[Any, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._program, name)

    def launch_kernel(self, compiled: Any, context: Any) -> Any:
        self.launched.append((compiled, context))
        return self._program.launch_kernel(compiled, context)


@contextmanager
def retain_contexts():
    """Keep Quadrants launch arguments alive for binding or external CUDA graph capture."""
    rt = impl.get_runtime()
    original = rt.prog
    proxy = _CapturingProgram(original)
    rt._prog = proxy
    try:
        yield proxy
    finally:
        rt._prog = original


class NedoBoundLaunch:
    """A quadrants kernel bound to one argument tuple; calling it launches the kernel on those arguments.

    Args:
        kernel: A ``@qd.kernel`` with no return value and no ``print``.
        *args: Its arguments, kept until :meth:`rebind`.
    """

    __slots__ = ("_args", "_contexts", "_kernel", "_tracker")

    def __init__(self, kernel: Callable[..., None], *args: Any):
        primal = getattr(kernel, "_primal", None)
        if primal is None or not hasattr(primal, "return_type"):
            gs.raise_exception(
                f"NedoBoundLaunch takes a @qd.kernel, got {kernel!r} (no `_primal` kernel, quadrants "
                f"{_quadrants_version()}).\n{_FIX}"
            )
        if primal.return_type or getattr(primal, "has_print", False):
            gs.raise_exception(
                f"NedoBoundLaunch cannot bind '{primal.func.__name__}': it returns a value or prints, which quadrants "
                "reads back after the launch and a bound launch would skip. Call the kernel directly."
            )
        self._kernel = kernel
        self._args = args
        # The (compiled kernel, launch context, weakref to program) of each fast-math setting, kept from quadrants' call
        self._contexts: dict[bool, tuple[Any, Any, weakref.ReferenceType[Any]]] = {}
        self._tracker = state_change._LAUNCH_TRACKER

    @property
    def args(self) -> tuple[Any, ...]:
        """The arguments every call launches the kernel on."""
        return self._args

    def rebind(self, *args: Any) -> None:
        """Take new arguments; the next call goes through quadrants again."""
        self._args = args
        self.invalidate()

    def invalidate(self) -> None:
        """Drop the kept launch contexts; the next call goes through quadrants again."""
        self._contexts.clear()

    def __call__(self) -> None:
        runtime = impl.get_runtime()
        tape = runtime.target_tape
        # A tracker recording this launch, or another tape: quadrants' own call, which reports the launch to it
        if tape is not None and (tape is not self._tracker or not tape.is_suspended):
            self._kernel(*self._args)
            return
        fast_math = impl.current_cfg().fast_math
        kept = self._contexts.get(fast_math)
        program = kept[2]() if kept is not None else None
        # A context belongs to the program that compiled it: a runtime initialized again has another one
        if kept is None or program is None or program is not runtime._prog:
            self._capture(fast_math)
            return
        program.launch_kernel(kept[0], kept[1])

    def _capture(self, fast_math: bool) -> None:
        """Launch through quadrants with the program stood in for, and keep the context of the launch."""
        program = impl.get_runtime().prog
        with retain_contexts() as capturing:
            self._kernel(*self._args)
        if len(capturing.launched) != 1:
            gs.raise_exception(
                f"NedoBoundLaunch expected one launch from a call of '{self._kernel._primal.func.__name__}' and saw "
                f"{len(capturing.launched)} (quadrants {_quadrants_version()}).\n{_FIX}"
            )
        compiled, context = capturing.launched[0]
        self._contexts[fast_math] = (compiled, context, weakref.ref(program))
