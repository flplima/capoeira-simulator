"""Find the people in a video of a roda, frame by frame, and keep the two who play.

A pose tracker (YOLO pose, 17 body points per person) follows everyone in the picture: the players and the people
standing around the roda. The players are the two who move the most at each moment. What is written per frame is
each player's 17 points in the picture, how sure the tracker is of each, and how many picture points make a metre
at that player (from the lengths of the trunk and legs, so it follows a player who goes nearer or further).

    uv run --with ultralytics --with lap python roda_video.py data/roda/<video>.mp4      # data/roda/<video>.npz
    uv run --with ultralytics --with lap python roda_video.py data/roda/<video>.mp4 --start 5 --end 95 --preview
    uv run python roda_video.py data/roda/<video>.mp4 --again --preview                  # choose the players again

The videos and what is read from them stay in data/ (private). roda_stats.py measures the jogo from the result.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

# The tracker's body points (COCO order).
NOSE, EAR_L, EAR_R, SHOULDER_L, SHOULDER_R, HIP_L, HIP_R = 0, 3, 4, 5, 6, 11, 12
KNEE_L, KNEE_R, ANKLE_L, ANKLE_R = 13, 14, 15, 16
BODY_M = 0.50 + 0.43 + 0.41  # m from the shoulders to the ankle along the trunk, thigh and shin of the app's body
SEEN = 0.3  # a body point the tracker is at least this sure of
LOOK_BACK = 0.33  # s over which a person's movement is measured
PLAYS = 0.06  # a person scoring this much is playing (body lengths moved in LOOK_BACK, weighed as in players())
STICKY = 0.04  # added to who stands where a player was a moment ago
NEAR = 0.75  # a player looks at least this large beside the largest person in the picture (the players are in front)
CENTRE = 0.45  # how far from the middle of the picture (in widths) a player still counts for 1/e
FORGET = 1.0  # s without a player before where it was stops counting
SCALE_WINDOW = 2.0  # s either side over which a player's size in the picture is taken


def body_px(points: np.ndarray, sure: np.ndarray) -> float:
    """Picture points from the shoulders to an ankle along the trunk and the longer-looking leg (nan: not seen)."""
    if min(sure[[SHOULDER_L, SHOULDER_R, HIP_L, HIP_R]]) < SEEN:
        return np.nan
    trunk = np.linalg.norm(points[[SHOULDER_L, SHOULDER_R]].mean(0) - points[[HIP_L, HIP_R]].mean(0))
    legs = [
        np.linalg.norm(points[hip] - points[knee]) + np.linalg.norm(points[knee] - points[ankle])
        for hip, knee, ankle in ((HIP_L, KNEE_L, ANKLE_L), (HIP_R, KNEE_R, ANKLE_R))
        if min(sure[[knee, ankle]]) >= SEEN
    ]
    return trunk + max(legs) if legs else np.nan


def track(video: str, fps: float, model: str, start: float, end: float) -> tuple[list[dict[int, tuple[np.ndarray, np.ndarray]]], float, tuple[int, int]]:
    """Everyone in every kept frame: {track id: (17 points, how sure)}. Also the kept frame rate and the picture's size."""
    from ultralytics import YOLO

    capture = cv2.VideoCapture(video)
    native = capture.get(cv2.CAP_PROP_FPS) or 30.0
    every = max(round(native / fps), 1)
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    yolo = YOLO(model, task="pose")
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    frames, index = [], 0
    while True:
        ok, picture = capture.read()
        if not ok or index / native >= end - start:
            break
        index += 1
        if (index - 1) % every:
            continue
        found = yolo.track(picture, persist=True, verbose=False, imgsz=640, conf=0.25, tracker="bytetrack.yaml")[0]
        people = {}
        if found.boxes.id is not None:
            for who, points, sure in zip(found.boxes.id.int().tolist(), found.keypoints.xy.numpy(), found.keypoints.conf.numpy()):
                people[who] = (points, sure)
        frames.append(people)
    return frames, native / every, size


def players(frames: list[dict], fps: float, width: int) -> tuple[np.ndarray, np.ndarray]:
    """The two people who play, at each frame, kept in the same order from frame to frame: those who move the most
    once the camera's own movement (what everyone in the picture shares) is taken away, favouring who is large and
    near the middle of the picture and who was a player a moment ago. A person whose track only just started counts
    only by where the players were. Returns points (frames, 2, 17, 2) and sure (frames, 2, 17); a player not found
    reads nan and 0."""
    back = max(round(LOOK_BACK * fps), 1)
    points = np.full((len(frames), 2, 17, 2), np.nan)
    sure = np.zeros((len(frames), 2, 17))
    last, lost = [None, None], [0.0, 0.0]
    for f, people in enumerate(frames):
        seen = {}
        for who, (now, conf) in people.items():
            size = body_px(now, conf)
            if np.isnan(size):
                continue
            before = frames[f - back].get(who) if f >= back else None
            both = (conf >= SEEN) & (before[1] >= SEEN) if before is not None else None
            moved = now[both] - before[0][both] if both is not None and both.sum() >= 6 else None
            seen[who] = (now, conf, size, moved)
        shifts = [moved.mean(0) for _, _, _, moved in seen.values() if moved is not None]
        camera = np.median(shifts, axis=0) if len(shifts) >= 3 else np.zeros(2)
        largest = max((size for _, _, size, _ in seen.values()), default=1.0)
        scored = []
        for who, (now, conf, size, moved) in seen.items():
            hips = now[[HIP_L, HIP_R]].mean(0)
            moving = float(np.linalg.norm(moved - camera, axis=1).mean() / size) if moved is not None else 0.0
            middle = np.exp(-(((hips[0] - width / 2) / (CENTRE * width)) ** 2))
            was = any(spot is not None and np.linalg.norm(hips - spot) < size for spot in last)
            score = moving * middle + (STICKY if was else 0.0)
            if score >= PLAYS and size >= NEAR * largest:
                scored.append((score, who))
        chosen = [people[who] for _, who in sorted(scored, reverse=True)[:2]]
        # Each chosen person goes to the player whose hips were nearest a moment ago.
        centres = [c[0][[HIP_L, HIP_R]].mean(0) for c in chosen]
        order = list(range(len(chosen)))
        if len(chosen) == 2 and last[0] is not None and last[1] is not None:
            straight = np.linalg.norm(centres[0] - last[0]) + np.linalg.norm(centres[1] - last[1])
            crossed = np.linalg.norm(centres[0] - last[1]) + np.linalg.norm(centres[1] - last[0])
            order = [0, 1] if straight <= crossed else [1, 0]
        elif len(chosen) == 1 and last[1] is not None and (last[0] is None or np.linalg.norm(centres[0] - last[1]) < np.linalg.norm(centres[0] - last[0])):
            order = [1]
        for slot in (0, 1):
            lost[slot] += 1 / fps
        for person, slot in zip(chosen, order):
            points[f, slot], sure[f, slot] = person
            last[slot], lost[slot] = person[0][[HIP_L, HIP_R]].mean(0), 0.0
        for slot in (0, 1):
            if lost[slot] > FORGET:
                last[slot] = None
    return points, sure


def metre(points: np.ndarray, sure: np.ndarray, fps: float) -> np.ndarray:
    """Picture points per metre at each player and frame: the body's length at its longest within a few seconds
    (a bent or turned body looks shorter than it is)."""
    length = np.array([[body_px(points[f, p], sure[f, p]) for p in (0, 1)] for f in range(len(points))])
    half = round(SCALE_WINDOW * fps)
    scale = np.full(length.shape, np.nan)
    for f in range(len(length)):
        window = length[max(f - half, 0) : f + half + 1]
        for p in (0, 1):
            seen = window[:, p][~np.isnan(window[:, p])]
            if len(seen) >= 3:
                scale[f, p] = np.percentile(seen, 90) / BODY_M
    return scale


def preview(video: str, out: str, points: np.ndarray, sure: np.ndarray, fps: float, start: float) -> None:
    """A copy of the video with the two players' points drawn, to check by eye that they are the players."""
    capture = cv2.VideoCapture(video)
    every = max(round((capture.get(cv2.CAP_PROP_FPS) or 30.0) / fps), 1)
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    index = 0
    while True:
        ok, picture = capture.read()
        if not ok or index // every >= len(points):
            break
        if index % every == 0:
            for p, colour in ((0, (0, 200, 255)), (1, (255, 120, 0))):
                for (x, y), conf in zip(points[index // every, p], sure[index // every, p]):
                    if conf >= SEEN:
                        cv2.circle(picture, (int(x), int(y)), 4, colour, -1)
            writer.write(picture)
        index += 1
    writer.release()


def load(path: Path) -> tuple[list[dict], float, tuple[int, int]]:
    """The tracker's people, as save() wrote them."""
    kept = np.load(path)
    frames: list[dict] = [{} for _ in range(int(kept["frames"]))]
    for f, who, points, sure in zip(kept["frame"], kept["who"], kept["points"], kept["sure"]):
        frames[f][int(who)] = (points, sure)
    return frames, float(kept["fps"]), tuple(kept["size"])


def save(path: Path, frames: list[dict], fps: float, size: tuple[int, int]) -> None:
    rows = [(f, who, points, sure) for f, people in enumerate(frames) for who, (points, sure) in people.items()]
    frame, who, points, sure = (np.array(column) for column in zip(*rows))
    np.savez_compressed(path, frame=frame, who=who, points=points, sure=sure, frames=len(frames), fps=fps, size=size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--fps", type=float, default=15.0, help="frames a second that are read")
    parser.add_argument("--start", type=float, default=0.0, help="s into the video where reading starts")
    parser.add_argument("--end", type=float, default=1e9, help="s into the video where it stops")
    parser.add_argument("--model", default="models/yolo11s-pose.pt", help="the pose tracker's weights (an OpenVINO export runs faster on a CPU)")
    parser.add_argument("--preview", action="store_true", help="also write <video>_players.mp4 with the players' points drawn")
    parser.add_argument("--again", action="store_true", help="choose the players again from the people already tracked")
    args = parser.parse_args()
    out = Path(args.video).with_suffix(".npz")
    everyone = out.with_name(out.stem + "_people.npz")
    if args.again:
        frames, fps, size = load(everyone)
    else:
        frames, fps, size = track(args.video, args.fps, args.model, args.start, args.end)
        save(everyone, frames, fps, size)
    points, sure = players(frames, fps, size[0])
    np.savez_compressed(out, points=points, sure=sure, metre=metre(points, sure, fps), fps=fps, size=size, start=args.start)
    found = sure.max(2) >= SEEN
    print(f"{out}: {len(frames)} frames at {fps:.1f} a second, both players found in {found.all(1).mean():.0%}, one or both in {found.any(1).mean():.0%}")
    if args.preview:
        preview(args.video, str(out.with_name(out.stem + "_players.mp4")), points, sure, fps, args.start)


if __name__ == "__main__":
    main()
