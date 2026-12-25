"""Per-process CPU thread limits for parallel experiment workers."""

from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path


THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _memory_quantity_gib(value, *, default_unit="mib"):
    """Parse a SLURM-style memory quantity into GiB."""

    text = str(value or "").strip().lower()
    if not text:
        return None
    multipliers = {
        "k": 1.0 / (1024.0 ** 2),
        "kb": 1.0 / (1024.0 ** 2),
        "kib": 1.0 / (1024.0 ** 2),
        "m": 1.0 / 1024.0,
        "mb": 1.0 / 1024.0,
        "mib": 1.0 / 1024.0,
        "g": 1.0,
        "gb": 1.0,
        "gib": 1.0,
        "t": 1024.0,
        "tb": 1024.0,
        "tib": 1024.0,
    }
    suffix = ""
    while text and text[-1].isalpha():
        suffix = text[-1] + suffix
        text = text[:-1]
    try:
        amount = float(text)
    except ValueError:
        return None
    factor = multipliers.get(suffix or default_unit)
    if factor is None or amount <= 0:
        return None
    return amount * factor


def allocated_memory_gib(cpu_budget):
    """Return the most restrictive visible SLURM/cgroup memory allocation."""

    candidates = []
    per_node = _memory_quantity_gib(os.environ.get("SLURM_MEM_PER_NODE"))
    if per_node is not None:
        candidates.append(per_node)
    per_cpu = _memory_quantity_gib(os.environ.get("SLURM_MEM_PER_CPU"))
    if per_cpu is not None:
        allocated_cpus = int(
            os.environ.get("SLURM_CPUS_PER_TASK") or cpu_budget
        )
        candidates.append(per_cpu * max(1, allocated_cpus))

    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if raw == "max":
                continue
            value = int(raw) / (1024.0 ** 3)
            # Ignore the sentinel-like enormous limits used by cgroup v1.
            if 0 < value < 1024.0 ** 2:
                candidates.append(value)
        except (OSError, ValueError):
            continue
    return min(candidates) if candidates else None


def suppress_known_optional_dependency_warnings() -> None:
    """Hide only Off-MOO warnings for task families outside this experiment."""

    from src.offline_moo_adapter import suppress_offline_moo_optional_warnings

    suppress_offline_moo_optional_warnings()


def set_worker_thread_environment(num_threads: int = 1) -> None:
    """Set native-library limits before NumPy/Torch are imported in workers."""

    num_threads = int(num_threads)
    if num_threads < 1:
        raise ValueError("num_threads must be positive.")
    value = str(num_threads)
    for name in THREAD_ENVIRONMENT_VARIABLES:
        os.environ[name] = value


def initialize_worker_threads(num_threads: int = 1) -> None:
    """Initialize one worker and cap native and already-loaded Torch pools.

    Do not import PyTorch solely to configure it.  Most main-runner methods do
    not use PyTorch, and eagerly loading it in every process wastes a material
    amount of memory when dozens of workers are active.  A later PyTorch import
    still observes the native thread environment configured below.
    """

    set_worker_thread_environment(num_threads)
    torch = sys.modules.get("torch")
    if torch is None:
        return
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits setting inter-op threads only before parallel work
        # starts. Repeated calls in a serial worker are harmless to ignore.
        pass


def safe_log_component(value) -> str:
    """Return a filesystem-safe component for one experiment-group log."""

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "item"


def group_log_path(output_dir, problem, size, offline_seed, method) -> Path:
    """Return the common per-group log path used by every runner."""

    filename = (
        f"{safe_log_component(problem)}_N{int(size)}_lhs{int(offline_seed)}_"
        f"{safe_log_component(method)}.log"
    )
    return Path(output_dir) / "logs" / filename


@contextlib.contextmanager
def redirect_process_output(log_path):
    """Redirect Python and native stdout/stderr from one worker to its log."""

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        sys.stdout.flush()
        sys.stderr.flush()
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        try:
            os.dup2(log_handle.fileno(), 1)
            os.dup2(log_handle.fileno(), 2)
            with contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(
                log_handle
            ):
                yield log_handle
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
            os.close(saved_stdout)
            os.close(saved_stderr)
