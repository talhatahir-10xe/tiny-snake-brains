"""Run an analysis command beside training without heating the CPU.

    python3 scripts/cool_run.py -- python3 scripts/route_consistency.py

The child runs at nice 19 with one thread; it is frozen (SIGSTOP) whenever the CPU package
reaches 75 C, and resumed (SIGCONT) below 65 C. Also: avoid the first minutes of a job (kernel compiles).
Added after two of my own analysis scripts pushed the CPU to 96 C next to a training job."""
import os
import signal
import subprocess
import sys
import time

import psutil

STOP_AT, RESUME_BELOW = 75.0, 65.0


def cpu_temp():
    t = psutil.sensors_temperatures()
    for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
        if t.get(key):
            pkg = [x.current for x in t[key] if "Package" in (x.label or "") or "Tctl" in (x.label or "")]
            return max(pkg) if pkg else max(x.current for x in t[key])
    return None


def main():
    cmd = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    p = subprocess.Popen(["nice", "-n", "19"] + cmd, env=env)
    frozen, frozen_s = False, 0.0
    while p.poll() is None:
        t = cpu_temp()
        if t is not None and not frozen and t >= STOP_AT:
            p.send_signal(signal.SIGSTOP); frozen = True; t0 = time.time()
        elif frozen and (t is None or t < RESUME_BELOW):
            p.send_signal(signal.SIGCONT); frozen = False; frozen_s += time.time() - t0
        time.sleep(0.5)
    if frozen_s:
        print(f"[cool_run] frozen {frozen_s:.0f} s in total to keep the CPU below {STOP_AT:.0f} C", file=sys.stderr)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
