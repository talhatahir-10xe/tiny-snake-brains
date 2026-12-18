"""The ONE entry point for long runs: python3 scripts/run_queue.py [--hours 8]

Runs every experiment step in priority order, each in its own process.
- Finished work is skipped; half-finished training resumes from checkpoints.
- If a step stops because the laptop got too hot, the queue waits until the
  laptop has fully cooled down (and at least 10 minutes), then resumes. After
  too many hot stops it gives up for good.
- Ctrl+C stops the current step safely (checkpoint first) and ends the queue.
- --hours sets a budget: no new training starts after it; running training
  wraps up and saves.
Safe to run again at any time, e.g. after restarting the laptop.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUEUE = ["E0", "BENCH", "CORE6", "SCRAMBLE6", "LADDER6", "MAP6", "CORE8", "SCRAMBLE8", "LADDER8", "MAP8",
         "JUMP6", "CORE10", "SCRAMBLE10", "E7", "E9_6", "E9_8", "JUMP8"]
EXIT_HOT, EXIT_STOPPED = 3, 4
MAX_HOT_STOPS = 6
LOG = Path(os.environ.get("SNAKE_OUT", ROOT)) / "results" / "queue_log.txt"


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wait_until_cool(stop, min_minutes=10):
    from snakelab.safety import Sensors
    s = Sensors()
    t0 = time.time()
    cool_streak = 0
    while True:
        g, _ = s.gpu()
        c = s.cpu()
        ok = (g is None or g < 60) and (c is None or c < 65)
        cool_streak = cool_streak + 1 if ok else 0
        if stop["flag"]:
            return
        if time.time() - t0 >= min_minutes * 60 and cool_streak >= 3:
            say(f"cooled down (GPU {g} C, CPU {c} C) after {(time.time() - t0) / 60:.0f} min")
            return
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="time budget from now (no new training after it)")
    ap.add_argument("--only", nargs="*", help="run only these steps")
    ap.add_argument("--deadline", type=float, help="absolute deadline (unix time); overrides --hours")
    args = ap.parse_args()
    deadline = args.deadline or (time.time() + args.hours * 3600)
    env = dict(os.environ, SNAKE_DEADLINE=str(deadline), PYTHONPATH=str(ROOT))
    steps = args.only or QUEUE
    say(f"queue start: {len(steps)} steps, budget {args.hours:.1f} h "
        f"(until {time.strftime('%H:%M', time.localtime(deadline))})")
    say("reminder: keep the laptop plugged in, on a hard flat surface, vents clear.")
    stop = {"flag": False}

    def handler(signum, frame):
        stop["flag"] = True
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

    hot_stops = 0
    done_steps = []
    qfile = ROOT / "configs" / "queue.txt"

    def next_step():
        order = steps
        if not args.only and qfile.exists():  # re-read each time: the order can be edited while the queue runs
            order = [l.split("#")[0].strip() for l in qfile.read_text().splitlines()]
            order = [l for l in order if l]
        for s_ in order:
            if s_ not in done_steps:
                return s_
        return None

    while not stop["flag"]:
        step = next_step()
        if step is None:
            break
        done_steps.append(step)
        retries = 0
        while not stop["flag"]:
            if time.time() > deadline:
                say("time budget used up; stopping the queue (everything is saved).")
                return
            say(f"step {step}: start")
            t0 = time.time()
            p = subprocess.Popen([sys.executable, "-u", "-m", "snakelab.experiments", step], cwd=ROOT, env=env)
            while p.poll() is None:
                try:
                    p.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    if stop["flag"]:
                        p.send_signal(signal.SIGINT)  # the step checkpoints and exits
                        p.wait()
            rc = p.returncode
            dt = (time.time() - t0) / 60
            if stop["flag"] or rc == EXIT_STOPPED:
                say(f"step {step}: stopped by request after {dt:.1f} min; progress saved. "
                    f"Resume with: python3 scripts/run_queue.py")
                return
            if rc == 0:
                say(f"step {step}: finished in {dt:.1f} min")
                if dt > 1 and os.environ.get("SNAKE_SAFETY") != "dev":
                    from snakelab.safety import Guard
                    m = Guard().cfg["duty_cycle"]["between_experiments_minutes"]
                    say(f"pause {m} min between experiments")
                    time.sleep(m * 60)
                break
            if rc == EXIT_HOT:
                hot_stops += 1
                say(f"step {step}: laptop too hot (stop #{hot_stops}); waiting for it to cool fully")
                if hot_stops > MAX_HOT_STOPS:
                    say("too many hot stops tonight; ending the queue to protect the laptop.")
                    return
                wait_until_cool(stop)
                continue
            retries += 1
            say(f"step {step}: crashed with exit code {rc} (attempt {retries})")
            if retries >= 2:
                say(f"step {step}: skipping after repeated crashes")
                break
            time.sleep(60)
    if not stop["flag"]:
        say("queue complete.")


if __name__ == "__main__":
    main()
