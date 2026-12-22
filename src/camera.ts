/** Camera angle presets for the 3D roda stage, as offsets from the live orbit target. */
export type CameraView = "3/4" | "side" | "top";

export const CAMERA_VIEWS: readonly CameraView[] = ["3/4", "side", "top"];

/** Offsets (x, y, z in metres) relative to the orbit target (y = 0.9 m). */
export const CAMERA_OFFSETS: Record<CameraView, readonly [number, number, number]> = {
  "3/4": [2.2, 0.4, 3.6],
  side: [4.1, 0.25, 0],
  top: [0.01, 4.3, 1.35],
};

/** Advance to the next camera preset (used by the C shortcut). */
export function nextCameraView(current: CameraView): CameraView {
  return CAMERA_VIEWS[(CAMERA_VIEWS.indexOf(current) + 1) % CAMERA_VIEWS.length];
}
