import time

import pytest
import torch

from snakelab import safety


def make_guard(tmp_path):
    g = safety.Guard(log_path=tmp_path / "thermal.csv")
    g.cfg["poll_seconds"] = 0.01
    return g


def test_hard_limit_saves_and_exits(tmp_path):
    g = make_guard(tmp_path)
    g.gpu_c, g.cpu_c = 90.0, 50.0
    saved = []
    with pytest.raises(safety.SafetyStop) as e:
        g.tick(lambda: saved.append(1))
    assert saved == [1] and e.value.code == safety.EXIT_HOT


def test_soft_limit_pauses_until_cool(tmp_path):
    g = make_guard(tmp_path)
    g.gpu_c, g.cpu_c = 76.0, 50.0
    saved = []
    import threading

    def cool_down():
        time.sleep(0.2)
        g.gpu_c = 60.0

    threading.Thread(target=cool_down).start()
    orig_sleep = time.sleep
    safety.time.sleep = lambda s: orig_sleep(min(s, 0.05))
    try:
        g.tick(lambda: saved.append(1))
    finally:
        safety.time.sleep = orig_sleep
    assert saved == [1] and g.state == "ok"


def test_stop_request_saves(tmp_path):
    g = make_guard(tmp_path)
    g.gpu_c = 40.0
    g.stop_requested = True
    saved = []
    with pytest.raises(safety.SafetyStop):
        g.tick(lambda: saved.append(1))
    assert saved == [1]


def test_atomic_save_and_rotation(tmp_path):
    p = tmp_path / "ck.pt"
    for i in range(5):
        safety.save_atomic({"i": i}, p, keep_last=3)
        time.sleep(1.01)
    assert safety.load_checkpoint(p)["i"] == 4
    assert len(list(tmp_path.glob("ck.2*.pt"))) <= 3
    # A corrupted main file falls back to the newest history copy.
    p.write_bytes(b"garbage")
    assert safety.load_checkpoint(p)["i"] == 4
