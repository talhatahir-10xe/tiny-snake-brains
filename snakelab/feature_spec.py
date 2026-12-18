"""Names, groups and cost tiers of the 55 candidate inputs.

Cost tiers make the "are the features doing the thinking?" question explicit:
  0 = local    (looks at the head's immediate surroundings or the snake itself)
  1 = geometry (scans a line or uses a global position: rays, food/tail offsets)
  2 = search   (runs a flood fill: a small planning step done *for* the model)
"""
from __future__ import annotations

GROUPS = {
    "danger": ["danger_F", "danger_L", "danger_R"],
    "rays": ["wall_dist_F", "wall_dist_L", "wall_dist_R",
             "body_dist_F", "body_dist_L", "body_dist_R"],
    "food": ["food_fwd", "food_side", "food_dist", "food_is_F", "food_is_L", "food_is_R"],
    "space": ["space_F", "space_L", "space_R"],
    "tail": ["tail_fwd", "tail_side", "tail_dist", "tail_reach_F", "tail_reach_L", "tail_reach_R"],
    "self": ["length_frac", "hunger", "head_row", "head_col"],
    "view": [f"view_r{r:+d}_c{c:+d}" for r in range(-2, 3) for c in range(-2, 3) if (r, c) != (0, 0)],
    "decoy": ["decoy_noise", "decoy_gauss", "decoy_episode"],
}

FEATURE_NAMES = [f for g in GROUPS.values() for f in g]
assert len(FEATURE_NAMES) == 55, len(FEATURE_NAMES)
INDEX = {f: i for i, f in enumerate(FEATURE_NAMES)}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}

TIER = {}
for f in FEATURE_NAMES:
    g = GROUP_OF[f]
    if g in ("space",) or f.startswith("tail_reach"):
        TIER[f] = 2
    elif g in ("rays", "food") or f in ("tail_fwd", "tail_side", "tail_dist", "head_row", "head_col"):
        TIER[f] = 1
    else:
        TIER[f] = 0
TIER_NAMES = {0: "local", 1: "geometry", 2: "search"}

# Plain-language labels for the website's brain view and the blog.
PLAIN = {
    "danger_F": "danger ahead", "danger_L": "danger on the left", "danger_R": "danger on the right",
    "wall_dist_F": "wall distance ahead", "wall_dist_L": "wall distance left", "wall_dist_R": "wall distance right",
    "body_dist_F": "body distance ahead", "body_dist_L": "body distance left", "body_dist_R": "body distance right",
    "food_fwd": "food ahead/behind", "food_side": "food right/left", "food_dist": "food distance",
    "food_is_F": "food is ahead", "food_is_L": "food is left", "food_is_R": "food is right",
    "space_F": "room if I go ahead", "space_L": "room if I go left", "space_R": "room if I go right",
    "tail_fwd": "tail ahead/behind", "tail_side": "tail right/left", "tail_dist": "tail distance",
    "tail_reach_F": "tail reachable ahead", "tail_reach_L": "tail reachable left", "tail_reach_R": "tail reachable right",
    "length_frac": "my length", "hunger": "hunger", "head_row": "my row", "head_col": "my column",
    "decoy_noise": "decoy: noise", "decoy_gauss": "decoy: gaussian noise", "decoy_episode": "decoy: constant per game",
}
def _view_label(r, c):
    # r < 0 is ahead of the head, c > 0 is to its right (relative frame)
    parts = ([f"{-r} ahead"] if r < 0 else [f"{r} behind"] if r > 0 else []) + \
            ([f"{c} right"] if c > 0 else [f"{-c} left"] if c < 0 else [])
    return "cell " + ", ".join(parts) + " blocked"


for _r in range(-2, 3):
    for _c in range(-2, 3):
        if (_r, _c) != (0, 0):
            PLAIN[f"view_r{_r:+d}_c{_c:+d}"] = _view_label(_r, _c)

NAMED_SETS = {
    "ALL": FEATURE_NAMES,
    "NO_VIEW": [f for f in FEATURE_NAMES if GROUP_OF[f] != "view"],
    "CLASSIC": ["danger_F", "danger_L", "danger_R", "food_is_F", "food_is_L", "food_is_R"],
    "NO_SEARCH": [f for f in FEATURE_NAMES if TIER[f] < 2],
}


def resolve(spec):
    """A named set, a group name, or a list of names -> list of feature names."""
    if isinstance(spec, str):
        if spec in NAMED_SETS:
            return list(NAMED_SETS[spec])
        if spec in GROUPS:
            return list(GROUPS[spec])
        return [spec]
    out = []
    for s in spec:
        out += [f for f in resolve(s) if f not in out]
    return out


def needs_search(names):
    return any(TIER[f] == 2 for f in names)
