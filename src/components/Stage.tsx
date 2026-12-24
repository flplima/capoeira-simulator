import { useEffect, useMemo, useRef, useSyncExternalStore, type RefObject } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Grid, OrbitControls } from "@react-three/drei";
import { Color, Vector3, type Mesh, type MeshBasicMaterial, type PerspectiveCamera } from "three";
import type { OrbitControls as OrbitControlsImpl } from "three/examples/jsm/controls/OrbitControls.js";
import { CAMERA_OFFSETS } from "../camera";
import { CapoeiraContext } from "../context";
import type { Playback } from "../playback";
import { Jogo } from "../sim/jogo";
import { loadJogoConfig, loadLive } from "../sim/loader";
import { LiveGinga } from "../sim/simulation";
import { berimbau } from "../music/berimbau";
import { activeStrokeIndex, toquePulse } from "../music/pulse";
import { DEFAULT_TOQUE, TOQUES, type Stroke } from "../music/toques";
import { buildRig, type Rig } from "../rig/rig";
import { Markers } from "../physics/markers";
import { FloorMarkers } from "./FloorMarkers";
import { FloorTriangle } from "./FloorTriangle";

const RODA_RADIUS = 2.4;
const RING_BASE = new Color("#3a3a40");
const PULSE_COLORS: Record<Stroke, Color> = {
  dong: new Color("#e0a82e"),
  ding: new Color("#f4cf6a"),
  chiado: new Color("#9e8650"),
};
/** Height the camera orbits around: the middle of the body, so it sits in the middle of the stage. */
const TARGET_Y = 0.9;
/** The trained ginga, kicks, esquiva and recovery (ml/export_web.py). */
const SIMULATION = `${import.meta.env.BASE_URL}data/sim/ginga/`;

/** The second player wears a blue corda. */
const PARTNER_PAINT = { corda: "#3f7fd0" };

/** Loads the live simulation and drives the rig from it every frame, in step with the machine. */
function Capoeirista({
  playback,
  rig,
  partnerRig,
  markers,
  partnerMarkers,
}: {
  playback: Playback;
  rig: Rig;
  partnerRig: Rig;
  markers: Markers;
  partnerMarkers: Markers;
}) {
  const actor = CapoeiraContext.useActorRef();
  const speed = CapoeiraContext.useSelector((s) => s.context.speed);
  const playing = CapoeiraContext.useSelector((s) => s.matches("playing"));
  const bpm = CapoeiraContext.useSelector((s) => s.context.bpm);
  const wantsJogo = CapoeiraContext.useSelector((s) => s.context.jogo);
  const playerMode = CapoeiraContext.useSelector((s) => s.context.playerMode);
  const sim = useSyncExternalStore(playback.subscribe, () => playback.sim);
  const jogo = useSyncExternalStore(playback.subscribe, () => playback.jogo);
  const bpmRef = useRef(bpm);
  const settings = useRef({ speed, playing });
  useEffect(() => {
    bpmRef.current = bpm;
    settings.current = { speed, playing };
  }, [bpm, speed, playing]);
  useEffect(() => {
    // The engine (MuJoCo as WebAssembly) and the networks load once, when the page opens.
    let cancelled = false;
    loadLive({ dir: SIMULATION })
      .then((live) => {
        if (cancelled) return live.dispose();
        Object.assign(live, { ...settings.current, bpm: bpmRef.current });
        live.reset(0);
        playback.sim = live;
      })
      .catch((error) => {
        if (cancelled) return;
        console.error("real-time physics unavailable", error);
        playback.error = String((error as Error)?.message ?? error);
      });
    return () => {
      cancelled = true;
      playback.sim?.dispose();
      playback.sim = null;
    };
  }, [playback]);
  useEffect(() => {
    // The second player is a body of its own, with the same engine and networks.
    if (!sim || !wantsJogo) return;
    const partner = new LiveGinga(sim.mujoco, sim.files);
    Object.assign(partner, { ...settings.current, bpm: sim.bpm });
    // With ?players=learned the two are played by the trained player network instead of the scripted rules (which
    // play if the network fails to load); with ?players=early, by that network with the one that reads a kick in
    // its wind-up, so the dodge starts before the foot is up. The scripted players read a wind-up with that one too
    // (tell.json): a kick of their own waits while the other's is coming.
    let jogo: Jogo | null = null;
    let cancelled = false;
    loadJogoConfig(SIMULATION, playerMode).then(({ net, tell }) => {
      if (cancelled) return;
      jogo = new Jogo([sim, partner], Math.random, net, tell);
      playback.jogo = jogo;
    });
    return () => {
      cancelled = true;
      playback.jogo = null;
      if (jogo) jogo.end(playback.sim === sim);
      else partner.dispose();
    };
  }, [playback, sim, wantsJogo, playerMode]);
  useEffect(() => {
    for (const g of playback.jogo?.players ?? (playback.sim ? [playback.sim] : [])) Object.assign(g, { speed, playing });
  }, [playback, speed, playing, jogo]);
  useEffect(() => {
    // A live simulation can't go back in time: stepping runs one control step.
    const sub = actor.on("step", () => (playback.jogo ?? playback.sim)?.stepOnce());
    return () => sub.unsubscribe();
  }, [actor, playback]);

  useFrame((_, delta) => {
    if (!playback.sim) return;
    // The policy and the physics run live; the music's bar keeps the ginga on the beat.
    (playback.jogo ?? playback.sim).update(Math.min(delta, 0.1), bpmRef.current, berimbau.barPhase());
    playback.sim.apply(rig);
    markers.observe();
    if (playback.jogo) {
      playback.jogo.players[1].apply(partnerRig);
      partnerMarkers.observe();
    }
  });
  return (
    <>
      <primitive object={rig.object} />
      {jogo && <primitive object={partnerRig.object} />}
    </>
  );
}

/** Keeps the orbit target on the capoeirista (between the two, in a jogo) and glides to requested camera presets. */
function Follow({ rigs }: { rigs: Rig[] }) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null;
  const cameraView = CapoeiraContext.useSelector((s) => s.context.camera);
  const cameraNonce = CapoeiraContext.useSelector((s) => s.context.cameraNonce);
  const transition = useRef<readonly [number, number, number] | null>(null);
  const hips = useMemo(() => new Vector3(), []);
  const one = useMemo(() => new Vector3(), []);
  const delta = useMemo(() => new Vector3(), []);
  const goal = useMemo(() => new Vector3(), []);

  useEffect(() => {
    if (cameraNonce > 0) transition.current = CAMERA_OFFSETS[cameraView];
  }, [cameraView, cameraNonce]);

  useEffect(() => {
    if (!controls) return;
    const cancel = () => {
      transition.current = null;
    };
    controls.addEventListener("start", cancel);
    return () => controls.removeEventListener("start", cancel);
  }, [controls]);

  useFrame(({ camera }, dt) => {
    if (!controls) return;
    hips.set(0, 0, 0);
    for (const rig of rigs) hips.addScaledVector(rig.bones.hips.getWorldPosition(one), 1 / rigs.length);
    hips.y = TARGET_Y;
    delta.copy(hips).sub(controls.target).multiplyScalar(1 - Math.exp(-dt * 3));
    controls.target.add(delta);
    camera.position.add(delta);
    if (transition.current) {
      const [ox, oy, oz] = transition.current;
      goal.set(controls.target.x + ox, controls.target.y + oy, controls.target.z + oz);
      camera.position.lerp(goal, 1 - Math.exp(-dt * 8));
      if (camera.position.distanceTo(goal) < 0.01) {
        camera.position.copy(goal);
        transition.current = null;
      }
    }
    controls.update();
  });
  return null;
}

/** Widen the lens on portrait screens so the whole figure, kicks included, stays in frame. */
function Lens() {
  const camera = useThree((s) => s.camera) as PerspectiveCamera;
  const aspect = useThree((s) => s.size.width / s.size.height);
  useEffect(() => {
    camera.fov = aspect < 0.8 ? 62 : aspect < 1.2 ? 46 : 36;
    camera.updateProjectionMatrix();
  }, [camera, aspect]);
  return null;
}

function Roda({
  playback,
  markRef,
  stripRef,
}: {
  playback: Playback;
  markRef: RefObject<HTMLSpanElement | null>;
  stripRef: RefObject<HTMLButtonElement | null>;
}) {
  const toqueId = CapoeiraContext.useSelector((s) => s.context.toque);
  const playing = CapoeiraContext.useSelector((s) => s.matches("playing"));
  const music = CapoeiraContext.useSelector((s) => s.context.music);
  const stateRef = useRef({
    toque: TOQUES.find((q) => q.id === toqueId) ?? DEFAULT_TOQUE,
    playing,
    music,
  });
  const ringMeshRef = useRef<Mesh>(null);
  const ringMatRef = useRef<MeshBasicMaterial>(null);
  const glowMatRef = useRef<MeshBasicMaterial>(null);
  const lastBeatRef = useRef(-1);
  const lastStrokeRef = useRef(-2);

  useEffect(() => {
    stateRef.current = {
      toque: TOQUES.find((q) => q.id === toqueId) ?? DEFAULT_TOQUE,
      playing,
      music,
    };
  }, [toqueId, playing, music]);

  useEffect(() => {
    const el = markRef.current;
    const strip = stripRef.current;
    return () => {
      el?.style.removeProperty("--beat");
      if (strip) strip.dataset.stroke = "-1";
    };
  }, [markRef, stripRef]);

  useFrame(() => {
    const { toque, playing: isPlaying, music: musicOn } = stateRef.current;
    const barPhase = berimbau.barPhase();
    const phase = barPhase ?? (isPlaying ? (playback.sim?.phase ?? null) : null);
    const { energy, stroke } = toquePulse(toque, phase);
    const level = energy * (barPhase !== null || musicOn ? 1 : 0.7);
    const targetColor = stroke ? PULSE_COLORS[stroke] : RING_BASE;

    if (ringMatRef.current) {
      ringMatRef.current.color.copy(RING_BASE).lerp(targetColor, level * 0.92);
    }
    if (ringMeshRef.current) {
      ringMeshRef.current.scale.setScalar(1 + level * 0.008);
    }
    if (glowMatRef.current) {
      glowMatRef.current.color.copy(targetColor);
      glowMatRef.current.opacity = level * 0.34;
    }
    const el = markRef.current;
    if (el && Math.abs(level - lastBeatRef.current) > 0.005) {
      lastBeatRef.current = level;
      el.style.setProperty("--beat", level.toFixed(3));
    }
    const strip = stripRef.current;
    const strokeIdx = activeStrokeIndex(toque, phase);
    if (strip && strokeIdx !== lastStrokeRef.current) {
      lastStrokeRef.current = strokeIdx;
      strip.dataset.stroke = String(strokeIdx);
    }
  });

  return (
    <group rotation-x={-Math.PI / 2}>
      <mesh position-z={-0.004}>
        <circleGeometry args={[14, 64]} />
        <meshStandardMaterial color="#1a1b1f" roughness={1} />
      </mesh>
      <mesh position-z={-0.001}>
        <ringGeometry args={[RODA_RADIUS - 0.045, RODA_RADIUS + 0.045, 128]} />
        <meshBasicMaterial ref={glowMatRef} color="#e0a82e" transparent opacity={0} depthWrite={false} />
      </mesh>
      <mesh ref={ringMeshRef}>
        <ringGeometry args={[RODA_RADIUS - 0.012, RODA_RADIUS + 0.012, 128]} />
        <meshBasicMaterial ref={ringMatRef} color="#3a3a40" />
      </mesh>
      <mesh>
        <ringGeometry args={[0.04, 0.055, 32]} />
        <meshBasicMaterial color="#34343a" />
      </mesh>
    </group>
  );
}

export function Stage({
  playback,
  markRef,
  stripRef,
}: {
  playback: Playback;
  markRef: RefObject<HTMLSpanElement | null>;
  stripRef: RefObject<HTMLButtonElement | null>;
}) {
  const rig = useMemo(() => buildRig(), []);
  const partnerRig = useMemo(() => buildRig(PARTNER_PAINT), []);
  const markers = useMemo(() => new Markers(rig), [rig]);
  const partnerMarkers = useMemo(() => new Markers(partnerRig), [partnerRig]);
  const sim = useSyncExternalStore(playback.subscribe, () => playback.sim);
  const jogo = useSyncExternalStore(playback.subscribe, () => playback.jogo);
  const guides = CapoeiraContext.useSelector((s) => s.context.guides);
  return (
    <Canvas camera={{ position: [2.2, 1.3, 3.6], fov: 36 }} dpr={[1, 2]}>
      <color attach="background" args={["#141518"]} />
      <fog attach="fog" args={["#141518", 7, 16]} />
      <hemisphereLight args={["#f3efe6", "#26262b", 1.1]} />
      <directionalLight position={[3, 6, 4]} intensity={2.2} />
      <directionalLight position={[-4, 3, -3]} intensity={0.6} color="#b9c4ff" />
      <Roda playback={playback} markRef={markRef} stripRef={stripRef} />
      {/* 25 cm cells, 1 m sections. */}
      <Grid
        position={[0, 0.001, 0]}
        infiniteGrid
        cellSize={0.25}
        cellThickness={0.6}
        cellColor="#2b2c32"
        sectionSize={1}
        sectionThickness={1.1}
        sectionColor="#3d3e46"
        fadeDistance={16}
        fadeStrength={1.4}
      />
      <ContactShadows position={[0, 0.001, 0]} scale={10} blur={2.2} opacity={0.65} far={2.5} resolution={512} />
      <Capoeirista playback={playback} rig={rig} partnerRig={partnerRig} markers={markers} partnerMarkers={partnerMarkers} />
      {sim && guides && <FloorTriangle points={sim.triangle} markers={markers} placement={() => sim.placement} />}
      {sim && guides && <FloorMarkers rig={rig} markers={markers} />}
      {jogo && guides && <FloorMarkers rig={partnerRig} markers={partnerMarkers} />}
      <OrbitControls
        makeDefault
        target={[0, TARGET_Y, 0]}
        minDistance={1.8}
        maxDistance={9}
        maxPolarAngle={Math.PI / 2 - 0.05}
        enablePan={false}
      />
      <Follow rigs={jogo ? [rig, partnerRig] : [rig]} />
      <Lens />
    </Canvas>
  );
}
