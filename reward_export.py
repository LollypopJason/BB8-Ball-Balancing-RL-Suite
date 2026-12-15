"""
reward_export.py
================

Reward functions over time, as a CSV: one column per reward function (all of them, not only the one being
trained with), their running sums per episode, and every term of every reward function. Written from the 3D
view's timeline (File -> Export -> Reward functions over time).

Columns: ``t`` (s), ``episode``, ``reward_used`` (the selected function), ``reward_<function>`` for each function,
``return_<function>`` (running sum since the episode started), then ``<function>.<term>`` for each term. A term
that was not active in a step (e.g. the stagnation penalty while moving) counts as 0.

Robot: functions ``standard`` and ``lagrange``. Head on a tilting board: ``hold`` and ``climb``.
"""
from __future__ import annotations

import csv
from typing import Dict, Iterable, List

REWARD_PREFIX = "reward_"
TERM_PREFIX = "term:"


def step_values(reward_used: float, reward_all: Dict[str, float], terms_all: Dict[str, Dict[str, float]]) -> Dict:
    """The per-step values the app records for the export (merged into the timeline frame)."""
    out = {"reward": float(reward_used)}
    for k, v in reward_all.items():
        out[REWARD_PREFIX + k] = float(v)
    for fn, terms in terms_all.items():
        for name, v in terms.items():
            out[f"{TERM_PREFIX}{fn}.{name}"] = float(v)
    return out


def write_reward_csv(frames: Iterable[dict], path: str) -> int:
    """``frames``: timeline frames {"t": s, "vals": {...}}. Returns the number of rows written."""
    frames = [f for f in frames if any(k.startswith(REWARD_PREFIX) for k in f["vals"])]
    funcs: List[str] = []
    terms: List[str] = []
    for f in frames:
        for k in f["vals"]:
            if k.startswith(REWARD_PREFIX) and k[len(REWARD_PREFIX):] not in funcs:
                funcs.append(k[len(REWARD_PREFIX):])
            elif k.startswith(TERM_PREFIX) and k[len(TERM_PREFIX):] not in terms:
                terms.append(k[len(TERM_PREFIX):])
    header = (["t", "episode", "reward_used"] + [REWARD_PREFIX + fn for fn in funcs]
              + [f"return_{fn}" for fn in funcs] + terms)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        ep, last_t = 1, None
        run = {fn: 0.0 for fn in funcs}
        for f in frames:
            t, v = float(f["t"]), f["vals"]
            if last_t is not None and t < last_t:          # the time starts again: a new episode
                ep += 1
                run = {fn: 0.0 for fn in funcs}
            last_t = t
            for fn in funcs:
                run[fn] += float(v.get(REWARD_PREFIX + fn, 0.0))
            w.writerow([f"{t:.4f}", ep, f"{float(v.get('reward', 0.0)):.6g}"]
                       + [f"{float(v.get(REWARD_PREFIX + fn, 0.0)):.6g}" for fn in funcs]
                       + [f"{run[fn]:.6g}" for fn in funcs]
                       + [f"{float(v.get(TERM_PREFIX + k, 0.0)):.6g}" for k in terms])
    return len(frames)


__all__ = ["step_values", "write_reward_csv"]
