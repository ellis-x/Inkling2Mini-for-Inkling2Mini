#!/Users/Shared/inkling2/py/bin/python
"""Run a command holding the machine-wide GPU lock: `dev/gpu_lock.py -- <command...>`.

Hidden evaluations hold this lock exclusively while they time an engine; other sessions run on this Mac at the
same time. Wrap every GPU-heavy run (engine runs, kernels, benchmarks) in it, keep each hold short (minutes).
"""
import fcntl, subprocess, sys

args = sys.argv[1:]
if args[:1] == ["--"]:
    args = args[1:]
with open("/Users/Shared/inkling2/gpu.lock", "a+") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    sys.exit(subprocess.call(args))
