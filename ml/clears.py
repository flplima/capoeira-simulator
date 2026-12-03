"""Which esquiva clears which kick, and how late it can start.

Two bodies play their clips face to face (roda.py). For every kick, on each leg:

- reach: the furthest the two triangles can be apart with the kicking leg still touching the other's head or
  trunk while the other only gingas;
- with the players `--apart` metres apart, and the other's ginga every sixteenth of a cycle ahead of the kicker's:
  whether the kick touches a body that only gingas (a threat), and whether each esquiva, on each side, started
  from its own base as the ginga reaches it, leaves the kick clear of the body.

    uv run python clears.py                # table on the terminal, data/clears.json
    uv run python clears.py --apart 1.1
"""

import argparse
import json

import numpy as np

from env_consts import DODGES, ENTRY_CENTRE, KICK_MOVES
from roda import Roda

DISTANCES = np.arange(0.7, 1.75, 0.1)  # m apart tried for the reach
OFFSETS = np.arange(16) / 16  # the other's ginga, in cycles ahead of the kicker's
LEAD = 0.25  # cycles of ginga before the kick, so an esquiva can start before it


def play(roda: Roda, apart: float, bpm: float, kick: str, leg: str, offset: float, dodge: tuple[str, str] | None = None) -> tuple[float, float]:
    """One kick by the first player, from the base it starts in: the nearest its leg comes to the other's body and
    to the other's head and trunk (m, negative: through it). dodge: (esquiva, side), started at its base."""
    roda.reset(apart, bpm, offset, phase=ENTRY_CENTRE[leg] - LEAD)
    kicker, other = roda.players
    if dodge:
        other.schedule(*dodge, ENTRY_CENTRE[dodge[1]])
    kicker.schedule(kick, leg, ENTRY_CENTRE[leg])
    body, trunk, kicked = np.inf, np.inf, False
    while not kicked or kicker.move is not None:
        roda.step()
        gap = roda.gap(0)
        if gap:
            kicked, body, trunk = True, min(body, gap[0]), min(trunk, gap[1])
    return body, trunk


def delay(leg: str, side: str, offset: float, period: float) -> float:
    """s from the kick starting to the esquiva starting (negative: the esquiva first)."""
    return float(((ENTRY_CENTRE[side] - offset - ENTRY_CENTRE[leg] + LEAD) % 1.0 - LEAD) * period)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apart", type=float, default=1.3, help="m between the players for the esquivas")
    parser.add_argument("--bpm", type=float, default=90.0)
    parser.add_argument("--out", default="data/clears.json")
    args = parser.parse_args()
    roda = Roda()
    period = roda.players[0].ref.period(args.bpm)
    known = {move for move, _, _ in roda.players[0].kicks.clips}
    kicks, dodges = [m for m in KICK_MOVES if m in known], [m for m in DODGES if m in known]
    table = {"apart": args.apart, "bpm": args.bpm, "offsets": OFFSETS.tolist(), "kicks": {}}
    print(f"at {args.apart:.1f} m, {args.bpm:.0f} bpm. Per esquiva: threats it clears, and the latest start that clears (s after the kick starts)")
    print(f"{'kick':20s} leg reach threats  " + "  ".join(f"{d[:9] + ':' + s:11s}" for d in dodges for s in "lr"))
    for kick in kicks:
        for leg in "lr":
            reach = max((d for d in DISTANCES if min(play(roda, d, args.bpm, kick, leg, o)[1] for o in OFFSETS[::4]) < 0), default=0.0)
            threat = [play(roda, args.apart, args.bpm, kick, leg, o)[0] < 0 for o in OFFSETS]
            row = {"reach": round(float(reach), 2), "threat": threat, "clears": {}}
            cells = []
            for dodge in dodges:
                for side in "lr":
                    clear = [play(roda, args.apart, args.bpm, kick, leg, o, (dodge, side))[0] > 0 for o in OFFSETS]
                    starts = [round(delay(leg, side, o, period), 2) for o in OFFSETS]
                    saved = [t for t, c, hit in zip(starts, clear, threat) if c and hit]
                    row["clears"][f"{dodge}:{side}"] = {"clear": clear, "delay": starts, "walks_in": sum(not c and not hit for c, hit in zip(clear, threat))}
                    cells.append(f"{len(saved):2d} {format(max(saved), '+.2f') if saved else '  —  '}   ")
            table["kicks"][f"{kick}:{leg}"] = row
            print(f"{kick:20s} {leg}   {reach:.1f} m  {sum(threat):2d}/{len(threat)}  " + "  ".join(cells), flush=True)
    with open(args.out, "w") as f:
        json.dump(table, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
