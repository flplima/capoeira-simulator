"""Measure a jogo from the players' body points that roda_video.py read from a video.

For each video, and for all together: how far apart the two players keep, how often and how long they kick, how
near a kick passes the other's head, what the other does about it (goes low, steps away, kicks too, stays), who
kicks after whom, how much of the time someone is low or upside down, how fast they move over the floor, how often
they change sides, and how long a ginga cycle takes.

    uv run python roda_stats.py data/roda/*.npz          # table on the terminal, data/roda/stats.json

Distances are in the picture, turned into metres by each player's own size in it: two players one behind the other
read nearer than they are, and a camera that moves adds to the speeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from roda_video import ANKLE_L, ANKLE_R, EAR_L, EAR_R, HIP_L, HIP_R, NOSE, SEEN, SHOULDER_L, SHOULDER_R

LOW = 0.65  # a player whose head is under this share of its standing height is low (esquiva, cocorinha, negativa)
# A kick: one foot up to within this share of the standing leg's length under the hips (a beginner's kick reaches
# about the hips), the other still at least that share of it under them.
FOOT_UP, FOOT_DOWN = 0.4, 0.6
JUMP = 4.0  # m/s the hips cannot move: a faster step is the tracker taking another person for the player
KICK_MIN, KICK_GAP = 0.2, 0.3  # s a kick lasts at least; s between two raised-foot stretches of one kick
AROUND = 0.3  # s before and after a kick in which the other's answer is looked for
AWAY = 0.3  # m further apart at the end of a kick: the other stepped away
SIDE_HOLD = 0.5  # s the players stay on their new sides for a change of sides to count


def runs(flags: np.ndarray, fps: float, shortest: float, gap: float) -> list[tuple[int, int]]:
    """Stretches of frames where flags is true, as (first, one past the last): gaps up to `gap` s joined, stretches
    under `shortest` s dropped."""
    found, start, last = [], None, None
    for f, on in enumerate(flags):
        if on:
            if start is not None and (f - last - 1) / fps > gap:
                found.append((start, last + 1))
                start = None
            start = f if start is None else start
            last = f
    if start is not None:
        found.append((start, last + 1))
    return [(a, b) for a, b in found if (b - a) / fps >= shortest]


def body(points: np.ndarray, sure: np.ndarray, metre: np.ndarray) -> dict[str, np.ndarray]:
    """One player's hips, head and ankles in metres (picture axes: x right, y down), nan where not seen."""

    def mean(ids: list[int]) -> np.ndarray:
        seen = sure[:, ids] >= SEEN
        total = np.where(seen[..., None], points[:, ids], 0.0).sum(1)
        return np.where(seen.any(1)[:, None], total / np.maximum(seen.sum(1), 1)[:, None], np.nan)

    def all_of(ids: list[int]) -> np.ndarray:
        return np.where((sure[:, ids] >= SEEN).all(1)[:, None], points[:, ids].mean(1), np.nan)

    scale = metre[:, None]
    ankles = np.where((sure[:, [ANKLE_L, ANKLE_R]] >= SEEN)[..., None], points[:, [ANKLE_L, ANKLE_R]], np.nan) / scale[:, None]
    return {"hips": all_of([HIP_L, HIP_R]) / scale, "shoulders": all_of([SHOULDER_L, SHOULDER_R]) / scale, "head": mean([NOSE, EAR_L, EAR_R]) / scale, "ankles": ankles}


def measure(path: str) -> dict:
    kept = np.load(path)
    fps = float(kept["fps"])
    players = [body(kept["points"][:, p], kept["sure"][:, p], kept["metre"][:, p]) for p in (0, 1)]
    frames = len(kept["points"])
    seconds = frames / fps
    out: dict = {"seconds": round(seconds, 1), "kicks": []}
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as quiet:
        quiet.filter(RuntimeWarning)
        floor = [np.nanmax(b["ankles"][:, :, 1], axis=1) for b in players]
        height = [floor[p] - players[p]["head"][:, 1] for p in (0, 1)]
        standing = [np.nanpercentile(h, 90) if np.isfinite(h).sum() > 10 else np.nan for h in height]
        low = [height[p] < LOW * standing[p] for p in (0, 1)]
        upside = [players[p]["head"][:, 1] > players[p]["hips"][:, 1] + 0.1 for p in (0, 1)]
        raised = []
        for b in players:
            under = b["ankles"][:, :, 1] - b["hips"][:, 1:2]  # m each ankle is under the hips
            leg = np.nanmedian(np.nanmax(under, axis=1))  # the standing leg, as long as it looks in the picture
            high, down = np.nanmin(under, axis=1), np.nanmax(under, axis=1)
            raised.append((high < FOOT_UP * leg) & (down > FOOT_DOWN * leg))
        apart = np.linalg.norm(players[0]["hips"] - players[1]["hips"], axis=1)
        both = np.isfinite(apart)
        out["both_seen"] = round(float(both.mean()), 2)
        out["apart"] = [round(float(x), 2) for x in np.nanpercentile(apart, [10, 50, 90])] if both.sum() > 10 else None
        kicking = np.zeros((2, frames), bool)
        for p in (0, 1):
            other = players[1 - p]
            for a, b in runs(raised[p], fps, KICK_MIN, KICK_GAP):
                kicking[p, a:b] = True
                foot = players[p]["ankles"][a:b]
                high = foot[np.arange(b - a), np.nanargmin(np.where(np.isnan(foot[:, :, 1]), np.inf, foot[:, :, 1]), axis=1)]
                miss = np.linalg.norm(high - other["head"][a:b], axis=1)
                around = slice(max(a - round(AROUND * fps), 0), b + round(AROUND * fps))
                went_low = np.flatnonzero(low[1 - p][around])
                d0, d1 = apart[max(a - 1, 0)], apart[min(b, frames - 1)]
                answer = "low" if len(went_low) else "away" if d1 - d0 > AWAY else "stayed"
                out["kicks"].append({
                    "t": round(a / fps, 1), "player": p, "seconds": round((b - a) / fps, 2),
                    "miss": None if np.isnan(miss).all() else round(float(np.nanmin(miss)), 2),
                    "apart": None if np.isnan(d0) else round(float(d0), 2),
                    "answer": answer,
                    "low_after": round(float(went_low[0] / fps - AROUND), 2) if len(went_low) else None,
                })
        for kick in out["kicks"]:
            a = round(kick["t"] * fps)
            if kick["answer"] == "stayed" and kicking[1 - kick["player"], max(a - 3, 0) : a + round((kick["seconds"] + AROUND) * fps)].any():
                kick["answer"] = "kicked too"
        out["kicks"].sort(key=lambda k: k["t"])
        seen = [np.isfinite(height[p]) for p in (0, 1)]
        any_seen = seen[0] | seen[1]
        share = lambda flags: round(float((flags & any_seen).sum() / max(any_seen.sum(), 1)), 2)  # noqa: E731
        out["share"] = {"kicking": share(kicking.any(0)), "low": share((low[0] & seen[0]) | (low[1] & seen[1])), "upside_down": share((upside[0] & seen[0]) | (upside[1] & seen[1]))}
        speeds = np.concatenate([np.linalg.norm(np.diff(b["hips"], axis=0), axis=1) * fps for b in players])
        speeds = speeds[speeds < JUMP]
        out["speed"] = [round(float(x), 2) for x in np.nanpercentile(speeds, [50, 90])] if np.isfinite(speeds).sum() > 10 else None
        side = np.sign(players[0]["hips"][:, 0] - players[1]["hips"][:, 0])
        held, changes, current, candidate = 0, 0, None, None
        for s in side[np.isfinite(side) & (side != 0)]:
            held = held + 1 if s == candidate else 1
            candidate = s
            if held >= SIDE_HOLD * fps and candidate != current:
                changes += current is not None
                current = candidate
        out["side_changes"] = changes
        out["cycle"] = cycle(players, kicking, low, fps)
    return out


def cycle(players: list[dict], kicking: np.ndarray, low: list[np.ndarray], fps: float) -> float | None:
    """s of one ginga cycle: the period at which the feet's side-to-side gap repeats, in stretches of 4 s or more
    with a player on its feet and not kicking (median over the stretches)."""
    periods = []
    for p, b in enumerate(players):
        gap = b["ankles"][:, 0, 0] - b["ankles"][:, 1, 0]
        calm = np.isfinite(gap) & ~kicking[p] & ~np.nan_to_num(low[p], nan=False).astype(bool)
        for a, c in runs(calm, fps, 4.0, 0.2):
            x = np.interp(np.arange(a, c), np.flatnonzero(calm[a:c]) + a, gap[a:c][calm[a:c]])
            x = x - x.mean()
            if x.std() < 0.05:
                continue
            lags = np.arange(round(1.0 * fps), min(round(4.0 * fps), len(x) // 2))
            if len(lags) < 3:
                continue
            match = np.array([np.dot(x[:-lag], x[lag:]) / (len(x) - lag) for lag in lags]) / x.var()
            best = int(np.argmax(match))
            if match[best] > 0.3:
                periods.append(lags[best] / fps)
    return round(float(np.median(periods)), 2) if periods else None


def summary(name: str, m: dict) -> str:
    kicks = m["kicks"]
    minutes = m["seconds"] / 60
    answers = {a: sum(k["answer"] == a for k in kicks) for a in ("low", "away", "kicked too", "stayed")}
    misses = [k["miss"] for k in kicks if k["miss"] is not None]
    lows = [k["low_after"] for k in kicks if k["low_after"] is not None]
    turns = sum(a["player"] != b["player"] for a, b in zip(kicks, kicks[1:]))
    lines = [
        f"{name}: {m['seconds']:.0f} s, both players seen {m['both_seen']:.0%} of it",
        f"  apart (m, 10 % / median / 90 %): {m['apart']}",
        f"  kicks: {len(kicks)} ({len(kicks) / minutes:.1f} a minute), median {np.median([k['seconds'] for k in kicks]) if kicks else 0:.2f} s with the foot over the hips",
        f"  a kick passes the other's head at (m, median): {np.median(misses) if misses else float('nan'):.2f}; nearest {min(misses) if misses else float('nan'):.2f}",
        f"  the other's answer: {answers}; goes low {np.median(lows) if lows else float('nan'):+.2f} s from the foot rising (median)",
        f"  the next kick is the other player's in {turns} of {max(len(kicks) - 1, 0)}",
        f"  share of the time: {m['share']}",
        f"  hips' speed in the picture (m/s, median / 90 %): {m['speed']}; sides changed {m['side_changes']} times ({m['side_changes'] / minutes:.1f} a minute)",
        f"  ginga cycle: {m['cycle']} s" + (f" ({240 / m['cycle']:.0f} bpm at four beats a cycle)" if m["cycle"] else ""),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+", help="the .npz files roda_video.py wrote")
    parser.add_argument("--out", default="data/roda/stats.json")
    args = parser.parse_args()
    results = {}
    for path in args.videos:
        if path.endswith("_people.npz"):
            continue
        results[Path(path).stem] = measure(path)
        print(summary(Path(path).stem, results[Path(path).stem]))
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
