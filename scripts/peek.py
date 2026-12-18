"""Quick look at a finished job: python3 scripts/peek.py core_n6"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
job = sys.argv[1]
j = json.loads((ROOT / "results" / "jobs" / f"{job}.json").read_text())
rows = [{"run": k, "exp": v["experiment"], "params": v["params"], "inputs": len(v["features"]),
         "fill": v["metrics"]["mean_fill"], "win": v["metrics"]["win_rate"],
         "spf": v["metrics"]["steps_per_food"], "wall": v["metrics"]["death_wall"],
         "self": v["metrics"]["death_self"], "starve": v["metrics"]["death_starve"]} for k, v in j["runs"].items()]
df = pd.DataFrame(rows).sort_values(["exp", "run"])
pd.set_option("display.width", 200)
print(f"{job}: {j['gens']} generations, {j['busy_s'] / 60:.1f} busy-min, {j['wall_s'] / 60:.1f} wall-min")
print(df.round(3).to_string(index=False))
