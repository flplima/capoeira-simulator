import { createActor } from "xstate";
import { describe, expect, it } from "vitest";
import { CAMERA_OFFSETS, CAMERA_VIEWS, nextCameraView } from "../src/camera";
import { capoeiraMachine } from "../src/machine";

describe("camera presets", () => {
  it("cycles cleanly through all camera presets and defines offsets for each", () => {
    expect(CAMERA_VIEWS).toEqual(["3/4", "side", "top"]);
    for (const view of CAMERA_VIEWS) {
      expect(CAMERA_OFFSETS[view]).toHaveLength(3);
    }
    expect(nextCameraView("3/4")).toBe("side");
    expect(nextCameraView("side")).toBe("top");
    expect(nextCameraView("top")).toBe("3/4");
  });

  it("updates camera view and increments cameraNonce in the state machine", () => {
    const actor = createActor(capoeiraMachine).start();
    expect(actor.getSnapshot().context.camera).toBe("3/4");
    expect(actor.getSnapshot().context.cameraNonce).toBe(0);

    actor.send({ type: "SET_CAMERA", view: "side" });
    expect(actor.getSnapshot().context.camera).toBe("side");
    expect(actor.getSnapshot().context.cameraNonce).toBe(1);

    // Selecting the active preset again still bumps cameraNonce so a manually orbited camera resets.
    actor.send({ type: "SET_CAMERA", view: "side" });
    expect(actor.getSnapshot().context.camera).toBe("side");
    expect(actor.getSnapshot().context.cameraNonce).toBe(2);

    actor.send({ type: "CYCLE_CAMERA" });
    expect(actor.getSnapshot().context.camera).toBe("top");
    expect(actor.getSnapshot().context.cameraNonce).toBe(3);

    actor.stop();
  });
});
