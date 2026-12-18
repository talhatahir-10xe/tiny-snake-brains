"""Keeping the laptop alive: thermal guard, cooling breaks, throttling, checkpoints.

Every long-running loop uses one shared :class:`Guard`:

    guard = get_guard()
    for it in range(...):
        guard.tick(save_fn)        # may sleep (cooling), save, or exit
        ... one training iteration ...
        guard.after_iteration()    # throttle to the target busy fraction

``tick`` handles, in order: a stop request (Ctrl+C / SIGTERM) -> save and exit;
hard temperature limit -> save and exit; soft limit -> save, sleep until cool;
duty-cycle break due -> save, sleep; periodic checkpoint due -> save.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import statistics
import sys
import threading
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXIT_HOT = 3
EXIT_STOPPED = 4


class SafetyStop(SystemExit):
    pass


def save_atomic(obj, path, keep_last=None):
    """torch.save to ``path.tmp`` then rename, so a crash never leaves a broken file.
    With ``keep_last``, ``path`` is treated as a stem and numbered files are rotated."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    if keep_last:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        hist = path.parent / f"{path.stem}.{stamp}{path.suffix}"
        shutil.copyfile(path, hist)
        olds = sorted(path.parent.glob(f"{path.stem}.2*{path.suffix}"))
        for p in olds[:-keep_last]:
            p.unlink(missing_ok=True)


def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # corrupted: fall back to the newest history copy
        print(f"[safety] could not read {path} ({e}); trying older copies", flush=True)
        for p in sorted(path.parent.glob(f"{path.stem}.2*{path.suffix}"), reverse=True):
            try:
                return torch.load(p, map_location="cpu", weights_only=False)
            except Exception:
                continue
    return None


class Sensors:
    def __init__(self, smooth=3):
        self.gpu_ok = False
        self.cpu_ok = False
        self._cpu_hist = []
        self.smooth = smooth
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
            pynvml.nvmlDeviceGetTemperature(self._h, 0)
            self.gpu_ok = True
        except Exception as e:
            self._nv_err = str(e)
        try:
            import psutil
            self._ps = psutil
            self.cpu_ok = self._cpu_raw() is not None
        except Exception:
            self.cpu_ok = False

    def gpu(self):
        if not self.gpu_ok:
            return None, None
        try:
            t = self._nv.nvmlDeviceGetTemperature(self._h, 0)
            u = self._nv.nvmlDeviceGetUtilizationRates(self._h).gpu
            return float(t), float(u)
        except Exception:
            return None, None

    def _cpu_raw(self):
        temps = self._ps.sensors_temperatures()
        for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
            if key in temps and temps[key]:
                pkg = [x.current for x in temps[key] if "Package" in (x.label or "") or "Tctl" in (x.label or "")]
                return max(pkg) if pkg else max(x.current for x in temps[key])
        return None

    def cpu(self):
        if not self.cpu_ok:
            return None
        try:
            v = self._cpu_raw()
        except Exception:
            return None
        if v is None:
            return None
        self._cpu_hist = (self._cpu_hist + [v])[-self.smooth:]
        return statistics.median(self._cpu_hist)


class Guard:
    def __init__(self, cfg_path=ROOT / "configs" / "safety.yaml", log_path=ROOT / "results" / "thermal_log.csv"):
        self.cfg = yaml.safe_load(open(cfg_path))
        self.sensors = Sensors(self.cfg["cpu"].get("smooth_readings", 3))
        self.log_path = Path(log_path)
        self.state = "ok"
        self.gpu_c = self.cpu_c = self.gpu_util = None
        self.peak_gpu = self.peak_cpu = 0.0
        self.stop_requested = False
        self._lock = threading.Lock()
        self._work_start = time.time()
        self._last_ckpt = time.time()
        self._iter_start = None
        self._t_start = time.time()
        self._thread = None
        self.paced_s = 0.0  # time slept by the fine-grained pacer during the current iteration
        self._pace_t = None
        self._pace_temp_t = 0.0
        self._pace_temp = None
        self.context = ""  # free-text label written to the log (current run)
        # SNAKE_SAFETY=dev: short development runs keep only the hard limit (emergency stop).
        # The long training queue always uses the full guard.
        self.dev = os.environ.get("SNAKE_SAFETY", "full") == "dev"

    # -- sensors thread -------------------------------------------------------
    def start(self, require_gpu_temp=True):
        if self._thread:
            return self
        if not self.sensors.gpu_ok and require_gpu_temp and os.environ.get("SNAKE_ALLOW_NO_GPU_TEMP") != "1":
            print("[safety] Cannot read the GPU temperature (pynvml). Refusing to start a long run.\n"
                  "  Check manually with: nvidia-smi --query-gpu=temperature.gpu --format=csv\n"
                  "  If you accept the risk, set SNAKE_ALLOW_NO_GPU_TEMP=1.", flush=True)
            raise SafetyStop(EXIT_HOT)
        if not self.sensors.cpu_ok:
            print("[safety] CPU temperature not readable on this OS; relying on GPU temperature and the duty cycle.", flush=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        self._log_f = open(self.log_path, "a", newline="")
        self._log = csv.writer(self._log_f)
        if new:
            self._log.writerow(["timestamp", "gpu_c", "cpu_c", "gpu_util", "state", "context"])
        self._install_signals()
        self._load_duty()
        self._poll()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    # The duty-cycle timer survives process restarts (each experiment is a subprocess).
    _duty_file = ROOT / "results" / ".duty_state.json"

    def _load_duty(self):
        try:
            d = json.loads(self._duty_file.read_text())
            idle = time.time() - d["last_seen"]
            if idle < self.cfg["duty_cycle"]["cool_minutes"] * 60:
                self._work_start = d["work_start"]  # short idle gaps between processes are not a rest
        except Exception:
            pass

    def _save_duty(self):
        try:
            self._duty_file.write_text(json.dumps({"work_start": self._work_start, "last_seen": time.time()}))
        except Exception:
            pass

    def _poll(self):
        g, u = self.sensors.gpu()
        c = self.sensors.cpu()
        with self._lock:
            self.gpu_c, self.gpu_util, self.cpu_c = g, u, c
            if g is not None:
                self.peak_gpu = max(self.peak_gpu, g)
            if c is not None:
                self.peak_cpu = max(self.peak_cpu, c)
        if self.state == "ok":
            self._save_duty()
        try:
            self._log.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), g, c, u, self.state, self.context])
            self._log_f.flush()
        except Exception:
            pass

    def _loop(self):
        hard_since = None
        while True:
            time.sleep(self.cfg["poll_seconds"])
            self._poll()
            if self.too_hot("hard"):
                hard_since = hard_since or time.time()
                # Main loop should react within one iteration. If it doesn't, stop the process.
                if time.time() - hard_since > 90:
                    print("[safety] HARD temperature limit persisted and the trainer did not stop; exiting now.", flush=True)
                    os._exit(EXIT_HOT)
            else:
                hard_since = None

    def _install_signals(self):
        if threading.current_thread() is not threading.main_thread():
            return

        def handler(signum, frame):
            if self.stop_requested:  # second Ctrl+C: leave immediately
                print("\n[safety] Second stop request: exiting without waiting.", flush=True)
                os._exit(EXIT_STOPPED)
            self.stop_requested = True
            print("\n[safety] Stop requested: will save a checkpoint and exit after this iteration "
                  "(press Ctrl+C again to force).", flush=True)

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    # -- temperature checks ---------------------------------------------------
    def too_hot(self, level):
        g, c = self.gpu_c, self.cpu_c
        key = {"hard": "hard_c", "soft": "soft_c"}[level]
        # Compile grace: for the first 90 s of a process, torch.compile builds kernels and the CPU
        # briefly reaches its own built-in throttle point (100 C) for 10-20 s. During that window
        # the CPU *emergency exit* is not used (pauses still are, and GPU limits always apply).
        cpu_hard_ok = not (level == "hard" and time.time() - self._t_start < self.cfg["cpu"].get("grace_s", 90))
        return (g is not None and g >= self.cfg["gpu"][key]) or (
            c is not None and c >= self.cfg["cpu"][key] and cpu_hard_ok)

    def cool_enough(self):
        g, c = self.gpu_c, self.cpu_c
        return ((g is None or g < self.cfg["gpu"]["resume_c"]) and
                (c is None or c < self.cfg["cpu"]["resume_c"]))

    def status(self):
        g = f"{self.gpu_c:.0f}C" if self.gpu_c is not None else "n/a"
        c = f"{self.cpu_c:.0f}C" if self.cpu_c is not None else "n/a"
        return f"GPU {g} CPU {c}"

    # -- called from training loops ---------------------------------------------
    def _sleep(self, seconds, why):
        self.state = why
        end = time.time() + seconds
        while time.time() < end:
            if self.stop_requested:
                break
            time.sleep(min(5, max(0.0, end - time.time())))
        self.state = "ok"

    def tick(self, save_fn=None, resume_hint="python3 scripts/run_queue.py"):
        """Call once per iteration, before doing work."""
        if self.stop_requested:
            if save_fn:
                save_fn()
            print(f"[safety] Stopped safely; progress saved. Resume with: {resume_hint}", flush=True)
            raise SafetyStop(EXIT_STOPPED)
        if self.too_hot("hard"):
            if save_fn:
                save_fn()
            print(f"[safety] Laptop too hot ({self.status()}): stopped safely. Resume with: {resume_hint}", flush=True)
            raise SafetyStop(EXIT_HOT)
        if self.dev:
            self._iter_start = None
            return
        if self.too_hot("soft"):
            if save_fn:
                save_fn()
            self._last_ckpt = time.time()
            print(f"[safety] Soft limit reached ({self.status()}): pausing until it cools down.", flush=True)
            self.state = "paused_hot"
            t0 = time.time()
            while not self.cool_enough():
                if self.stop_requested or self.too_hot("hard"):
                    return self.tick(save_fn, resume_hint)
                time.sleep(5)
            print(f"[safety] Cooled to {self.status()} after {time.time() - t0:.0f}s; resuming.", flush=True)
            self.state = "ok"
            self._work_start = time.time()
        work = self.cfg["duty_cycle"]["work_minutes"] * 60
        if time.time() - self._work_start >= work:
            if save_fn:
                save_fn()
            self._last_ckpt = time.time()
            cool = self.cfg["duty_cycle"]["cool_minutes"] * 60
            print(f"[safety] Scheduled cooling break: {cool / 60:.0f} min ({self.status()}).", flush=True)
            self._sleep(cool, "cooling_break")
            print(f"[safety] Break over ({self.status()}).", flush=True)
            self._work_start = time.time()
            return self.tick(save_fn, resume_hint)
        if save_fn and time.time() - self._last_ckpt >= self.cfg["checkpoint"]["every_minutes"] * 60:
            save_fn()
            self._last_ckpt = time.time()
        self._iter_start = time.time()
        self.paced_s = 0.0

    def pace(self, reset=False):
        """Fine-grained duty cycling *inside* an iteration (called every few env steps).

        This laptop's GPU goes from 64 C to 80 C in about 5 s at full load, faster than a
        generation lasts, so pausing between iterations alone overshoots. Here the GPU
        temperature is read every 0.5 s and the busy fraction is lowered as it rises, so
        the GPU settles at a steady temperature below the soft limit instead of spiking."""
        now = time.time()
        if reset or self._pace_t is None or now - self._pace_t > 5:
            self._pace_t = now
            return
        if now - self._pace_temp_t > 0.5:
            self._pace_temp = self.sensors.gpu()[0]
            try:
                self._pace_cpu = self.sensors._cpu_raw()
            except Exception:
                self._pace_cpu = None
            self._pace_temp_t = now
        t, tc = self._pace_temp, getattr(self, "_pace_cpu", None)
        if t is None and tc is None:
            self._pace_t = now
            return
        f = 1.0
        pc = self.cfg.get("pacing", {})
        for temp, table in ((t, pc.get("gpu_busy_fraction", [])), (tc, pc.get("cpu_busy_fraction", []))):
            if temp is None:
                continue
            for thr, frac in table:  # the hotter of the two sets the duty cycle
                if temp >= thr:
                    f = min(f, frac)
        if f < 1:
            busy = now - self._pace_t
            nap = min(busy * (1 - f) / f, 4.0)
            time.sleep(nap)
            self.paced_s += nap
        # Hard ceiling inside the loop: long stretches without iteration boundaries (a big final
        # evaluation, figure scripts) never reach tick(), so at the pause limits hold right here
        # until the hardware has cooled a little (at most 3 min, then carry on paced).
        g_soft, c_hold = self.cfg["gpu"]["soft_c"], pc.get("cpu_hold_c", 92)
        if (t is not None and t >= g_soft) or (tc is not None and tc >= c_hold):
            t_hold = time.time()
            while time.time() - t_hold < 180 and not self.stop_requested:
                time.sleep(1.0)
                t = self.sensors.gpu()[0]
                try:
                    tc = self.sensors._cpu_raw()
                except Exception:
                    tc = None
                if (t is None or t < g_soft - 6) and (tc is None or tc < c_hold - 12):
                    break
            self.paced_s += time.time() - t_hold
            self._pace_temp, self._pace_cpu, self._pace_temp_t = t, tc, time.time()
        self._pace_t = time.time()

    def after_iteration(self):
        """Sleep so the average busy fraction stays at the configured target
        (counting what the in-iteration pacer already slept)."""
        if self._iter_start is None:
            return
        elapsed = time.time() - self._iter_start
        busy = elapsed - self.paced_s
        f = self.cfg["throttle"]["busy_fraction"]
        if 0 < f < 1:
            time.sleep(max(0.0, min(busy * (1 - f) / f - self.paced_s, 30)))
        self._iter_start = None
        self.paced_s = 0.0

    def between_experiments(self):
        if self.dev:
            return
        m = self.cfg["duty_cycle"]["between_experiments_minutes"]
        print(f"[safety] {m} min pause between experiments ({self.status()}).", flush=True)
        self._sleep(m * 60, "between_runs")
        if self.stop_requested:
            raise SafetyStop(EXIT_STOPPED)

    def mark_checkpoint(self):
        self._last_ckpt = time.time()


_GUARD = None


def pace():
    """Called from inner game loops; a no-op unless a guard is running (and not in dev mode)."""
    g = _GUARD
    if g is not None and g._thread is not None and not g.dev:
        g.pace()


def get_guard(start=True):
    global _GUARD
    if _GUARD is None:
        _GUARD = Guard()
    if start:
        _GUARD.start()
    return _GUARD


def describe_platform():
    import platform
    s = Sensors()
    lines = [f"OS: {platform.system()} {platform.release()}",
             f"GPU temperature: {'readable' if s.gpu_ok else 'NOT readable'}",
             f"CPU temperature: {'readable' if s.cpu_ok else 'not available on this OS'}"]
    return "\n".join(lines)
