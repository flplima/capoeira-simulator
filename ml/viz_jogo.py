"""Render a recorded jogo (scripts/record-jogo.ts) as a video at real speed, from two cameras that do not move: from
the side, and from above, where the distance between the two players reads directly (the app's camera follows the
pair from close, and two players one behind the other look glued there).

    MUJOCO_GL=egl uv run python viz_jogo.py jogo.json jogo.mp4

The second player is drawn darker. A line of the floor's grid is 1 m.
"""

import json
import subprocess
import sys

import mujoco
import numpy as np

from roda import PREFIX

SIZE = (640, 360)  # of each view


def model(xml: str = "humanoid.xml") -> mujoco.MjModel:
    """Two bodies, the second darker, and a camera at the side and one above, both looking at the middle of the roda."""
    spec = mujoco.MjSpec.from_file(xml)
    spec.attach(mujoco.MjSpec.from_file(xml), prefix=PREFIX[1], frame=spec.worldbody.add_frame())
    spec.worldbody.add_camera(name="jogo_side", pos=[5.5, 1.1, 0.0], quat=[0.7071, 0.0, 0.7071, 0.0])
    spec.worldbody.add_camera(name="jogo_above", pos=[0.0, 7.0, 0.0], quat=[0.7071, -0.7071, 0.0, 0.0])
    m = spec.compile()
    for i in range(m.ngeom):
        if m.geom(i).name.startswith(PREFIX[1]):
            m.geom_rgba[i, :3] *= 0.45
    return m


def main() -> None:
    recording = json.loads(open(sys.argv[1]).read())
    m = model()
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=SIZE[1], width=SIZE[0])
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{2 * SIZE[1]}", "-r", str(recording["fps"]), "-i", "-", "-pix_fmt", "yuv420p", sys.argv[2]],
        stdin=subprocess.PIPE,
    )
    for frame in recording["frames"]:
        d.qpos[:] = frame
        mujoco.mj_forward(m, d)
        views = []
        for camera in ("jogo_side", "jogo_above"):
            renderer.update_scene(d, camera=camera)
            views.append(renderer.render())
        encoder.stdin.write(np.concatenate(views, axis=0).tobytes())
    encoder.stdin.close()
    encoder.wait()
    print(f"{len(recording['frames'])} frames at {recording['fps']:.0f} a second → {sys.argv[2]}")


if __name__ == "__main__":
    main()
