import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { Frame3D, PickedBodyInfo, PointerMode, SceneManifest, SimOverlays, SurfacePreset } from '@/types';

const SURFACE_STYLES: Record<
  SurfacePreset,
  {
    floorHex: number;
    gridMajor: number;
    gridMinor: number;
    roughness: number;
    metalness: number;
    bgHex: number;
  }
> = {
  asphalt: {
    floorHex: 0xf2f5fa,
    gridMajor: 0xcbd5e1,
    gridMinor: 0xe2e8f0,
    roughness: 0.82,
    metalness: 0.02,
    bgHex: 0xf5f7fb,
  },
  rubber: {
    floorHex: 0xe8edf4,
    gridMajor: 0x94a3b8,
    gridMinor: 0xd5dde8,
    roughness: 0.94,
    metalness: 0.0,
    bgHex: 0xf3f6fa,
  },
  wet_tile: {
    floorHex: 0xeaf2fb,
    gridMajor: 0x93c5fd,
    gridMinor: 0xdbeafe,
    roughness: 0.2,
    metalness: 0.08,
    bgHex: 0xf2f7fd,
  },
  ice: {
    floorHex: 0xdcf2ff,
    gridMajor: 0x38bdf8,
    gridMinor: 0xbae6fd,
    roughness: 0.09,
    metalness: 0.14,
    bgHex: 0xedf8ff,
  },
};

const DARK_SURFACE_STYLES: Record<
  SurfacePreset,
  {
    floorHex: number;
    gridMajor: number;
    gridMinor: number;
    roughness: number;
    metalness: number;
    bgHex: number;
  }
> = {
  asphalt: {
    floorHex: 0x171b24,
    gridMajor: 0x30394b,
    gridMinor: 0x1f2533,
    roughness: 0.85,
    metalness: 0.04,
    bgHex: 0x11151d,
  },
  rubber: {
    floorHex: 0x151821,
    gridMajor: 0x2c3445,
    gridMinor: 0x1d222e,
    roughness: 0.94,
    metalness: 0.01,
    bgHex: 0x10131b,
  },
  wet_tile: {
    floorHex: 0x151d2b,
    gridMajor: 0x2f5387,
    gridMinor: 0x1e2c44,
    roughness: 0.18,
    metalness: 0.14,
    bgHex: 0x101722,
  },
  ice: {
    floorHex: 0x142433,
    gridMajor: 0x2574a9,
    gridMinor: 0x193852,
    roughness: 0.08,
    metalness: 0.2,
    bgHex: 0x0f1a26,
  },
};

function decodeFloat32Base64(b64: string): Float32Array {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(len / 4));
}

export interface ViewportCallbacks {
  onPickBody?: (info: PickedBodyInfo | null) => void;
  onPerturbDrag?: (dx: number, dy: number, bodyName: string, clear?: boolean) => void;
  onIkDrag?: (bodyName: string, targetPos: [number, number, number]) => void;
  onThrowClick?: (azimuthDeg: number, targetHeightM: number) => void;
  onFps?: (fps: number) => void;
  onWebGLError?: (reason: string) => void;
}

export class MuJoCoViewport {
  private container: HTMLElement;
  private callbacks: ViewportCallbacks;

  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private pmrem: THREE.PMREMGenerator;
  private envRT: THREE.WebGLRenderTarget;

  // Root rotated -90 deg on X so MuJoCo Z-up maps directly onto Three.js Y-up
  private worldGroup: THREE.Group;
  private geomsGroup: THREE.Group;
  private ghostGroup: THREE.Group;
  private overlayGroup: THREE.Group;

  // Floor & lighting
  private floorMesh: THREE.Mesh;
  private shadowPlane: THREE.Mesh;
  private floorMat: THREE.MeshStandardMaterial;
  private floorGrid: THREE.GridHelper;
  private keyLight: THREE.DirectionalLight;
  private fog: THREE.FogExp2;
  private stageTheme: 'dark' | 'light' = 'light';
  private currentSurface: SurfacePreset = 'asphalt';

  // Geom caches
  private manifest: SceneManifest | null = null;
  private geomMeshes: Array<THREE.Mesh | null> = [];
  private ghostMeshes: Array<THREE.Mesh | null> = [];
  private ghostMaterial: THREE.MeshStandardMaterial;
  private ghostVisible = true;
  private geomRoles: string[] = [];
  private visualPickTargets: THREE.Mesh[] = [];
  private originalEmissive = new Map<THREE.Mesh, THREE.Color>();
  private selectedBodyId: number | null = null;
  private latestFrame: Frame3D | null = null;

  // Overlays
  private overlays: SimOverlays = {
    contact_points: false,
    contact_forces: true,
    com: true,
    joint_axes: false,
    collision_hulls: false,
    trail: true,
  };
  private comSphere: THREE.Mesh;
  private comRing: THREE.Mesh;
  private comPlumb: THREE.Line;
  private copRing: THREE.Mesh;
  private trailLine: THREE.Line;
  private trailPositions = new Float32Array(160 * 3);
  private trailCount = 0;
  private trailPoints: THREE.Vector3[] = [];
  private contactArrows: Array<{
    group: THREE.Group;
    shaft: THREE.Mesh;
    head: THREE.Mesh;
    dot: THREE.Mesh;
    mat: THREE.MeshStandardMaterial;
  }> = [];
  private jointAxisGroup: THREE.Group;
  private perturbArrowGroup: THREE.Group;
  private perturbShaft: THREE.Mesh;
  private perturbHead: THREE.Mesh;
  private ikTargetSphere: THREE.Mesh;

  // Interaction state
  private pointerMode: PointerMode = 'orbit';
  private raycaster = new THREE.Raycaster();
  private pointerNDC = new THREE.Vector2();
  private dragging = false;
  private dragBodyName = '';
  private dragStartX = 0;
  private dragStartY = 0;
  private dragPlane = new THREE.Plane();
  private lastDragSend = 0;
  private pointerDownPos = { x: 0, y: 0 };

  // Camera transition & CoM tracking
  private camLerpTarget: { pos: THREE.Vector3; look: THREE.Vector3; alpha: number } | null = null;
  private followCom = false;
  private lastFollowCom: THREE.Vector3 | null = null;

  // Animation loop & FPS
  private rafId: number | null = null;
  private disposed = false;
  private resizeObserver: ResizeObserver;
  private frameCounter = 0;
  private fpsClock = performance.now();
  private reusableMat4 = new THREE.Matrix4();
  private reusableVecA = new THREE.Vector3();
  private reusableVecB = new THREE.Vector3();
  private reusableQuat = new THREE.Quaternion();
  private upY = new THREE.Vector3(0, 1, 0);

  constructor(container: HTMLElement, callbacks: ViewportCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    const w = Math.max(container.clientWidth, 320);
    const h = Math.max(container.clientHeight, 240);

    try {
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'WebGL unavailable';
      callbacks.onWebGLError?.(msg);
      throw err;
    }

    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.outline = 'none';
    container.appendChild(this.renderer.domElement);

    // Bright Daylight Cyclorama Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf5f7fb);
    this.fog = new THREE.FogExp2(0xf4f6fb, 0.028);
    this.scene.fog = this.fog;

    // Soft studio HDR environment reflections
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRT = this.pmrem.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.52;

    // Camera & smooth damped controls
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 80);
    this.camera.position.set(2.35, 1.55, 2.25);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.85, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.maxPolarAngle = Math.PI * 0.492;
    this.controls.minDistance = 0.35;
    this.controls.maxDistance = 14;
    this.controls.update();

    // 3-point bright architectural studio lighting (crisp contact shadows + high silhouette separation)
    const hemi = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 0.68);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xfffdf9, 1.65);
    this.keyLight.position.set(3.8, 7.0, 4.4);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 0.5;
    this.keyLight.shadow.camera.far = 22;
    const d = 3.0;
    this.keyLight.shadow.camera.left = -d;
    this.keyLight.shadow.camera.right = d;
    this.keyLight.shadow.camera.top = d;
    this.keyLight.shadow.camera.bottom = -d;
    this.keyLight.shadow.bias = -0.00035;
    this.keyLight.shadow.normalBias = 0.018;
    this.scene.add(this.keyLight);
    this.scene.add(this.keyLight.target);

    const rimLight = new THREE.DirectionalLight(0xcfe2ff, 0.88);
    rimLight.position.set(-4.2, 4.2, -4.4);
    this.scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xf1f5f9, 0.40);
    fillLight.position.set(-3.0, 2.0, 3.6);
    this.scene.add(fillLight);

    // Seamless porcelain studio floor + dedicated crisp contact-shadow catcher + architectural measurement grid
    this.floorMat = new THREE.MeshStandardMaterial({
      color: 0xf0f4fa,
      roughness: 0.82,
      metalness: 0.02,
    });
    const floorGeom = new THREE.CircleGeometry(28, 72);
    floorGeom.rotateX(-Math.PI / 2);
    this.floorMesh = new THREE.Mesh(floorGeom, this.floorMat);
    this.floorMesh.receiveShadow = true;
    this.floorMesh.position.y = -0.001;
    this.scene.add(this.floorMesh);

    this.shadowPlane = new THREE.Mesh(
      floorGeom,
      new THREE.ShadowMaterial({ color: 0x0f172a, opacity: 0.24 }),
    );
    this.shadowPlane.receiveShadow = true;
    this.shadowPlane.position.y = 0.0002;
    this.scene.add(this.shadowPlane);

    this.floorGrid = new THREE.GridHelper(18, 36, 0xbdcadb, 0xdce4ef);
    this.floorGrid.position.y = 0.0008;
    (this.floorGrid.material as THREE.Material).transparent = true;
    (this.floorGrid.material as THREE.Material).opacity = 0.65;
    this.scene.add(this.floorGrid);

    // World container converting MuJoCo Z-up -> Three.js Y-up
    this.worldGroup = new THREE.Group();
    this.worldGroup.rotation.x = -Math.PI / 2;
    this.scene.add(this.worldGroup);

    this.geomsGroup = new THREE.Group();
    this.ghostGroup = new THREE.Group();
    this.ghostGroup.visible = false;
    this.overlayGroup = new THREE.Group();
    this.worldGroup.add(this.geomsGroup);
    this.worldGroup.add(this.ghostGroup);
    this.worldGroup.add(this.overlayGroup);

    this.ghostMaterial = new THREE.MeshStandardMaterial({
      color: 0x0071e3,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.25,
      roughness: 0.35,
      metalness: 0.1,
      transparent: true,
      opacity: 0.26,
      depthWrite: false,
    });

    // --- Overlays ---
    // COM sphere + ground ring + plumb line
    this.comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.036, 20, 16),
      new THREE.MeshStandardMaterial({
        color: 0x059669,
        emissive: 0x059669,
        emissiveIntensity: 0.32,
        roughness: 0.25,
      }),
    );
    this.comRing = new THREE.Mesh(
      new THREE.RingGeometry(0.048, 0.072, 32),
      new THREE.MeshBasicMaterial({ color: 0x059669, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
    );
    const plumbGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, 1),
    ]);
    this.comPlumb = new THREE.Line(
      plumbGeo,
      new THREE.LineBasicMaterial({ color: 0x059669, transparent: true, opacity: 0.65 }),
    );
    this.copRing = new THREE.Mesh(
      new THREE.RingGeometry(0.025, 0.044, 24),
      new THREE.MeshBasicMaterial({ color: 0x2563eb, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
    );
    this.copRing.visible = false;

    this.overlayGroup.add(this.comSphere, this.comRing, this.comPlumb, this.copRing);

    // Motion Trail (pre-allocated Float32Array buffer avoids BufferGeometry resize warnings)
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.BufferAttribute(this.trailPositions, 3));
    trailGeo.setDrawRange(0, 0);
    this.trailLine = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({ color: 0x2563eb, transparent: true, opacity: 0.55 }),
    );
    this.trailLine.frustumCulled = false;
    this.overlayGroup.add(this.trailLine);

    // Contact Force Arrow Pool (16 reusable 3D arrows)
    const shaftGeo = new THREE.CylinderGeometry(0.008, 0.008, 1, 10);
    shaftGeo.translate(0, 0.5, 0);
    const headGeo = new THREE.ConeGeometry(0.022, 0.065, 12);
    headGeo.translate(0, 0.0325, 0);
    const dotGeo = new THREE.SphereGeometry(0.016, 12, 10);

    for (let i = 0; i < 16; i++) {
      const mat = new THREE.MeshStandardMaterial({
        color: 0x2563eb,
        emissive: 0x1d4ed8,
        emissiveIntensity: 0.2,
        roughness: 0.35,
      });
      const group = new THREE.Group();
      const shaft = new THREE.Mesh(shaftGeo, mat);
      const head = new THREE.Mesh(headGeo, mat);
      const dot = new THREE.Mesh(dotGeo, mat);
      group.add(shaft, head, dot);
      group.visible = false;
      this.overlayGroup.add(group);
      this.contactArrows.push({ group, shaft, head, dot, mat });
    }

    // Joint Axes Group
    this.jointAxisGroup = new THREE.Group();
    this.jointAxisGroup.visible = false;
    this.overlayGroup.add(this.jointAxisGroup);

    // Perturb Force Arrow
    const pMat = new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      emissive: 0xe11d48,
      emissiveIntensity: 0.35,
      roughness: 0.3,
    });
    this.perturbArrowGroup = new THREE.Group();
    this.perturbShaft = new THREE.Mesh(shaftGeo, pMat);
    this.perturbHead = new THREE.Mesh(headGeo, pMat);
    this.perturbArrowGroup.add(this.perturbShaft, this.perturbHead);
    this.perturbArrowGroup.visible = false;
    this.overlayGroup.add(this.perturbArrowGroup);

    // IK Target Sphere
    this.ikTargetSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.038, 18, 14),
      new THREE.MeshStandardMaterial({
        color: 0x2563eb,
        emissive: 0x3b82f6,
        emissiveIntensity: 0.5,
        transparent: true,
        opacity: 0.85,
      }),
    );
    this.ikTargetSphere.visible = false;
    this.overlayGroup.add(this.ikTargetSphere);

    // Pointer Events
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', this.handlePointerDown);
    window.addEventListener('pointermove', this.handlePointerMove);
    window.addEventListener('pointerup', this.handlePointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.animate();
  }

  public setPointerMode(mode: PointerMode): void {
    this.pointerMode = mode;
    this.controls.enabled = mode === 'orbit';
    this.renderer.domElement.style.cursor =
      mode === 'orbit' ? 'grab' : mode === 'throw' ? 'crosshair' : 'pointer';
    if (mode !== 'ik') this.ikTargetSphere.visible = false;
  }

  public setOverlays(next: Partial<SimOverlays>): void {
    this.overlays = { ...this.overlays, ...next };
    // Update collision hull visibility immediately
    this.geomMeshes.forEach((mesh, idx) => {
      if (!mesh) return;
      if (this.geomRoles[idx] === 'collision') {
        mesh.visible = Boolean(this.overlays.collision_hulls);
      }
    });
    this.comSphere.visible = Boolean(this.overlays.com);
    this.comRing.visible = Boolean(this.overlays.com);
    this.comPlumb.visible = Boolean(this.overlays.com);
    this.trailLine.visible = Boolean(this.overlays.trail ?? true);
    if (!this.overlays.contact_forces && !this.overlays.contact_points) {
      this.contactArrows.forEach((a) => (a.group.visible = false));
      this.copRing.visible = false;
    }
    this.jointAxisGroup.visible = Boolean(this.overlays.joint_axes);
  }

  public setStageTheme(theme: 'dark' | 'light'): void {
    this.stageTheme = theme;
    this.renderer.toneMappingExposure = theme === 'dark' ? 1.16 : 1.06;
    const shadowMat = this.shadowPlane.material as THREE.ShadowMaterial;
    if (shadowMat) {
      shadowMat.opacity = theme === 'dark' ? 0.42 : 0.24;
    }
    this.setSurfaceStyle(this.currentSurface);
  }

  public setSurfaceStyle(preset: SurfacePreset): void {
    this.currentSurface = preset;
    const table = this.stageTheme === 'dark' ? DARK_SURFACE_STYLES : SURFACE_STYLES;
    const s = table[preset] ?? table.asphalt;
    this.floorMat.color.setHex(s.floorHex);
    this.floorMat.roughness = s.roughness;
    this.floorMat.metalness = s.metalness;
    this.floorMat.needsUpdate = true;
    (this.scene.background as THREE.Color).setHex(s.bgHex);
    this.fog.color.setHex(s.bgHex);

    this.scene.remove(this.floorGrid);
    this.floorGrid.geometry.dispose();
    if (Array.isArray(this.floorGrid.material)) {
      this.floorGrid.material.forEach((m) => m.dispose());
    } else {
      this.floorGrid.material.dispose();
    }
    this.floorGrid = new THREE.GridHelper(18, 36, s.gridMajor, s.gridMinor);
    this.floorGrid.position.y = 0.0005;
    (this.floorGrid.material as THREE.Material).transparent = true;
    (this.floorGrid.material as THREE.Material).opacity =
      this.stageTheme === 'dark' ? (preset === 'ice' ? 0.72 : 0.6) : preset === 'ice' ? 0.62 : 0.55;
    this.scene.add(this.floorGrid);
  }

  public setGhostVisible(v: boolean): void {
    this.ghostVisible = v;
    if (!v) {
      this.ghostGroup.visible = false;
    } else if (
      this.latestFrame?.ghost_geom_xpos_b64 &&
      this.latestFrame?.ghost_geom_xmat_b64 &&
      this.ghostMeshes.length > 0
    ) {
      this.applyFrame(this.latestFrame);
    }
  }

  public setFollowCom(v: boolean): void {
    this.followCom = v;
    if (!v) {
      this.lastFollowCom = null;
    }
  }

  public setCameraPreset(preset: 'hero' | 'front' | 'side' | 'top' | 'reset'): void {
    this.lastFollowCom = null;
    const b = this.manifest?.robot_bounds;
    const latestCom = this.followCom ? (this.latestFrame?.com_xyz ?? this.latestFrame?.telemetry?.com_xyz) : null;
    const cx = latestCom && latestCom.length === 3 ? latestCom[0] : (b?.center?.[0] ?? 0);
    const cy = latestCom && latestCom.length === 3 ? latestCom[1] : (b?.center?.[1] ?? 0);
    const cz = b?.center?.[2] ?? 0.85;
    const r = Math.max(b?.radius ?? 0.95, 0.22);
    // Widen distance slightly in wide/short embedded stages so head & feet clear top/bottom HUD cleanly
    const aspect = this.camera.aspect || 1.4;
    const wideScale = aspect > 2.1 ? 1.28 : 1.0;
    const dist = r * 2.85 * wideScale;
    // Shift lookat slightly downward in short viewports so robot feet clear the floating bottom dock
    const yShift = aspect > 2.1 ? -0.10 : 0.0;
    const look = new THREE.Vector3(cx, cz + yShift, -cy);
    const pos = new THREE.Vector3();

    switch (preset) {
      case 'front':
        pos.set(look.x + dist, look.y + r * 0.15, look.z);
        break;
      case 'side':
        pos.set(look.x, look.y + r * 0.15, look.z + dist);
        break;
      case 'top':
        pos.set(look.x + 0.05, look.y + dist * 1.15, look.z + 0.05);
        break;
      case 'hero':
      case 'reset':
      default:
        pos.set(look.x + dist * 0.72, look.y + dist * 0.34, look.z + dist * 0.66);
        break;
    }
    this.camLerpTarget = { pos, look, alpha: 0 };
  }

  public focusOnPointMuJoCo(pt: [number, number, number], radius = 0.45): void {
    const look = new THREE.Vector3(pt[0], pt[2], -pt[1]);
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    if (dir.lengthSq() < 0.01) dir.set(0.7, 0.3, 0.7).normalize();
    const pos = look.clone().addScaledVector(dir, Math.max(radius * 2.2, 0.75));
    this.camLerpTarget = { pos, look, alpha: 0 };
  }

  public syncServerCamera(cam: {
    azimuth: number;
    elevation: number;
    distance_scale: number;
    pan?: number[];
  }): void {
    const b = this.manifest?.robot_bounds;
    const cx = b?.center?.[0] ?? 0;
    const cy = b?.center?.[1] ?? 0;
    const cz = b?.center?.[2] ?? 0.85;
    const r = Math.max(b?.radius ?? 0.95, 0.22);
    const panX = Number(cam.pan?.[0] ?? 0) || 0;
    const panY = Number(cam.pan?.[1] ?? 0) || 0;
    const look = new THREE.Vector3(cx + panX, cz, -(cy + panY));
    const az = ((Number(cam.azimuth) || 125) * Math.PI) / 180;
    const el = ((Number(cam.elevation) || -14) * Math.PI) / 180;
    const dist = Math.max(0.45, Math.min(13.0, r * (Number(cam.distance_scale) || 2.85)));
    const mx = -Math.cos(el) * Math.cos(az) * dist;
    const my = -Math.cos(el) * Math.sin(az) * dist;
    const mz = -Math.sin(el) * dist;
    const pos = new THREE.Vector3(look.x + mx, Math.max(0.12, look.y + mz), look.z - my);
    this.camLerpTarget = { pos, look, alpha: 0 };
  }

  public clearTrail(): void {
    this.trailPoints = [];
    this.trailCount = 0;
    this.trailLine.geometry.setDrawRange(0, 0);
    this.lastFollowCom = null;
  }

  public loadScene(manifest: SceneManifest, meshBinBuffer: ArrayBuffer): void {
    this.clearSceneMeshes();
    this.manifest = manifest;
    this.clearTrail();

    // Parse binary buffer: all float32 vertices first, then all uint32 indices
    let totalVerts = 0;
    for (const m of manifest.meshes) {
      totalVerts = Math.max(totalVerts, m.vert_offset + m.vert_count);
    }
    const vertByteLen = totalVerts * 3 * 4;
    const allVerts = new Float32Array(meshBinBuffer, 0, totalVerts * 3);
    const allFaces = new Uint32Array(
      meshBinBuffer,
      vertByteLen,
      Math.max(0, Math.floor((meshBinBuffer.byteLength - vertByteLen) / 4)),
    );

    // Pre-build BufferGeometry per mesh_id
    const meshGeoCache = new Map<number, THREE.BufferGeometry>();
    for (const m of manifest.meshes) {
      const vSlice = allVerts.slice(m.vert_offset * 3, (m.vert_offset + m.vert_count) * 3);
      const fSlice = allFaces.slice(m.face_offset * 3, (m.face_offset + m.face_count) * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(vSlice, 3));
      geo.setIndex(new THREE.BufferAttribute(fSlice, 1));
      geo.computeVertexNormals();
      meshGeoCache.set(m.id, geo);
    }

    // Build Three.js Meshes for all geoms
    this.geomMeshes = new Array(manifest.ngeom).fill(null);
    this.ghostMeshes = new Array(manifest.ngeom).fill(null);
    this.ghostGroup.visible = false;
    this.geomRoles = new Array(manifest.ngeom).fill('visual');
    this.visualPickTargets = [];

    for (const g of manifest.geoms) {
      this.geomRoles[g.id] = g.role;
      if (g.role === 'floor' || g.type === 'plane') continue;

      let geo: THREE.BufferGeometry | null = null;
      if (g.type === 'mesh' && g.mesh_id >= 0) {
        geo = meshGeoCache.get(g.mesh_id) ?? null;
      } else if (g.type === 'box') {
        geo = new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
      } else if (g.type === 'sphere') {
        geo = new THREE.SphereGeometry(Math.max(g.size[0], 0.005), 24, 18);
      } else if (g.type === 'ellipsoid') {
        geo = new THREE.SphereGeometry(1, 22, 16);
        geo.scale(g.size[0], g.size[1], g.size[2]);
      } else if (g.type === 'cylinder') {
        geo = new THREE.CylinderGeometry(g.size[0], g.size[0], Math.max(g.size[1] * 2, 0.004), 22);
        geo.rotateX(Math.PI / 2);
      } else if (g.type === 'capsule') {
        geo = new THREE.CapsuleGeometry(g.size[0], Math.max(g.size[1] * 2, 0.002), 10, 18);
        geo.rotateX(Math.PI / 2);
      }
      if (!geo) continue;

      const isCollision = g.role === 'collision';
      const isProp = g.role === 'prop' || Boolean(g.is_projectile) || g.body_name.startsWith('ball_proj_');
      const [r, gr, b, a] = g.rgba;
      const color = new THREE.Color(r, gr, b);

      // Enhance silhouette contrast slightly for bright porcelain daylight studio
      if (!isCollision && !isProp && !g.is_ramp && r > 0.82 && gr > 0.82 && b > 0.82) {
        color.setRGB(r * 0.86, gr * 0.88, b * 0.91);
      }

      const mat = isCollision
        ? new THREE.MeshStandardMaterial({
            color: 0x3b82f6,
            wireframe: true,
            transparent: true,
            opacity: 0.32,
          })
        : new THREE.MeshStandardMaterial({
            color,
            roughness: g.roughness ?? (isProp ? 0.32 : 0.42),
            metalness: g.metalness ?? (isProp ? 0.08 : 0.24),
            transparent: a < 0.98,
            opacity: a,
          });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.matrixAutoUpdate = false;
      if (g.pos && g.mat && g.pos.length === 3 && g.mat.length === 9) {
        mesh.matrix.set(
          g.mat[0], g.mat[1], g.mat[2], g.pos[0],
          g.mat[3], g.mat[4], g.mat[5], g.pos[1],
          g.mat[6], g.mat[7], g.mat[8], g.pos[2],
          0, 0, 0, 1,
        );
        mesh.matrixWorldNeedsUpdate = true;
      }
      mesh.castShadow = !isCollision;
      mesh.receiveShadow = !isCollision;
      mesh.visible = !isCollision || Boolean(this.overlays.collision_hulls);
      mesh.userData = {
        geom_id: g.id,
        geom_name: g.name,
        body_id: g.body_id,
        body_name: g.body_name,
        role: g.role,
        is_projectile: isProp,
      };

      this.geomsGroup.add(mesh);
      this.geomMeshes[g.id] = mesh;
      if (g.role === 'visual') {
        this.visualPickTargets.push(mesh);
        const gMesh = new THREE.Mesh(geo, this.ghostMaterial);
        gMesh.matrixAutoUpdate = false;
        gMesh.castShadow = false;
        gMesh.receiveShadow = false;
        gMesh.renderOrder = 1;
        if (g.pos && g.mat && g.pos.length === 3 && g.mat.length === 9) {
          gMesh.matrix.copy(mesh.matrix);
          gMesh.matrixWorldNeedsUpdate = true;
        }
        this.ghostGroup.add(gMesh);
        this.ghostMeshes[g.id] = gMesh;
      }
    }

    this.setCameraPreset('hero');
  }

  public applyFrame(frame: Frame3D): void {
    this.latestFrame = frame;

    if (frame.geom_xpos_b64 && frame.geom_xmat_b64 && this.geomMeshes.length > 0) {
      const xpos = decodeFloat32Base64(frame.geom_xpos_b64);
      const xmat = decodeFloat32Base64(frame.geom_xmat_b64);
      const count = Math.min(this.geomMeshes.length, Math.floor(xpos.length / 3), Math.floor(xmat.length / 9));
      const m4 = this.reusableMat4;

      for (let i = 0; i < count; i++) {
        const mesh = this.geomMeshes[i];
        if (!mesh) continue;
        const pi = i * 3;
        const mi = i * 9;
        m4.set(
          xmat[mi], xmat[mi + 1], xmat[mi + 2], xpos[pi],
          xmat[mi + 3], xmat[mi + 4], xmat[mi + 5], xpos[pi + 1],
          xmat[mi + 6], xmat[mi + 7], xmat[mi + 8], xpos[pi + 2],
          0, 0, 0, 1,
        );
        mesh.matrix.copy(m4);
        mesh.matrixWorldNeedsUpdate = true;
      }
    }

    // Update Ghost Reference layer (shares exact BufferGeometry with visual meshes)
    if (
      this.ghostVisible &&
      frame.ghost_geom_xpos_b64 &&
      frame.ghost_geom_xmat_b64 &&
      this.ghostMeshes.length > 0
    ) {
      const gxpos = decodeFloat32Base64(frame.ghost_geom_xpos_b64);
      const gxmat = decodeFloat32Base64(frame.ghost_geom_xmat_b64);
      const gCount = Math.min(
        this.ghostMeshes.length,
        Math.floor(gxpos.length / 3),
        Math.floor(gxmat.length / 9),
      );
      const m4 = this.reusableMat4;

      for (let i = 0; i < gCount; i++) {
        const gMesh = this.ghostMeshes[i];
        if (!gMesh) continue;
        const pi = i * 3;
        const mi = i * 9;
        m4.set(
          gxmat[mi], gxmat[mi + 1], gxmat[mi + 2], gxpos[pi],
          gxmat[mi + 3], gxmat[mi + 4], gxmat[mi + 5], gxpos[pi + 1],
          gxmat[mi + 6], gxmat[mi + 7], gxmat[mi + 8], gxpos[pi + 2],
          0, 0, 0, 1,
        );
        gMesh.matrix.copy(m4);
        gMesh.matrixWorldNeedsUpdate = true;
      }
      this.ghostGroup.visible = true;
    } else {
      this.ghostGroup.visible = false;
    }

    // Update COM overlay & trail
    const com = frame.com_xyz ?? frame.telemetry?.com_xyz;
    const fell = Boolean(frame.telemetry?.fell ?? frame.metrics?.fell);
    const tilt = Number(frame.telemetry?.tilt_deg ?? 0);

    if (com && com.length === 3) {
      const showCom = Boolean(this.overlays.com);
      this.comSphere.visible = showCom;
      this.comRing.visible = showCom;
      this.comPlumb.visible = showCom;

      this.comSphere.position.set(com[0], com[1], com[2]);
      this.comRing.position.set(com[0], com[1], 0.005);

      const posAttr = this.comPlumb.geometry.getAttribute('position') as THREE.BufferAttribute;
      posAttr.setXYZ(0, com[0], com[1], 0.005);
      posAttr.setXYZ(1, com[0], com[1], com[2]);
      posAttr.needsUpdate = true;

      const statusHex = fell ? 0xe11d48 : tilt > 14 ? 0xd97706 : 0x059669;
      (this.comSphere.material as THREE.MeshStandardMaterial).color.setHex(statusHex);
      (this.comSphere.material as THREE.MeshStandardMaterial).emissive.setHex(statusHex);
      (this.comRing.material as THREE.MeshBasicMaterial).color.setHex(statusHex);
      (this.comPlumb.material as THREE.LineBasicMaterial).color.setHex(statusHex);

      // Update Trail (zero-allocation ring update)
      const showTrail = Boolean(this.overlays.trail ?? true);
      this.trailLine.visible = showTrail;
      if (showTrail) {
        const last = this.trailPoints[this.trailPoints.length - 1];
        const cur = new THREE.Vector3(com[0], com[1], com[2]);
        if (!last || last.distanceToSquared(cur) > 0.00015) {
          this.trailPoints.push(cur);
          if (this.trailPoints.length > 160) this.trailPoints.shift();
          this.trailCount = this.trailPoints.length;
          for (let ti = 0; ti < this.trailCount; ti++) {
            const tp = this.trailPoints[ti];
            this.trailPositions[ti * 3] = tp.x;
            this.trailPositions[ti * 3 + 1] = tp.y;
            this.trailPositions[ti * 3 + 2] = tp.z;
          }
          const attr = this.trailLine.geometry.getAttribute('position') as THREE.BufferAttribute;
          attr.needsUpdate = true;
          this.trailLine.geometry.setDrawRange(0, this.trailCount);
        }
      }

      // Keep shadow frustum centered near robot
      this.keyLight.position.set(com[0] + 3.8, 7.0, -com[1] + 4.4);
      this.keyLight.target.position.set(com[0], 0, -com[1]);
      this.keyLight.target.updateMatrixWorld();

      // Smooth horizontal CoM camera tracking (MuJoCo (x,y,z) -> Three.js (x,z,-y))
      if (this.followCom) {
        if (this.lastFollowCom) {
          const dx = com[0] - this.lastFollowCom.x;
          const dz = -(com[1] - this.lastFollowCom.y);
          if (Number.isFinite(dx) && Number.isFinite(dz) && (Math.abs(dx) > 1e-6 || Math.abs(dz) > 1e-6)) {
            this.controls.target.x += dx;
            this.controls.target.z += dz;
            this.camera.position.x += dx;
            this.camera.position.z += dz;
            if (this.camLerpTarget) {
              this.camLerpTarget.pos.x += dx;
              this.camLerpTarget.pos.z += dz;
              this.camLerpTarget.look.x += dx;
              this.camLerpTarget.look.z += dz;
            }
          }
        } else {
          this.lastFollowCom = new THREE.Vector3();
        }
        this.lastFollowCom.set(com[0], com[1], com[2]);
      }
    }

    // Center of Pressure (CoP) ring
    const cop = frame.cop_xyz ?? frame.telemetry?.cop_xyz;
    if (cop && (this.overlays.contact_forces || this.overlays.com)) {
      this.copRing.visible = true;
      this.copRing.position.set(cop[0], cop[1], 0.006);
    } else {
      this.copRing.visible = false;
    }

    // Contact Force Arrows
    const showContacts = Boolean(this.overlays.contact_forces || this.overlays.contact_points);
    const contacts = frame.contacts ?? [];
    for (let i = 0; i < this.contactArrows.length; i++) {
      const slot = this.contactArrows[i];
      if (!showContacts || i >= contacts.length) {
        slot.group.visible = false;
        continue;
      }
      const c = contacts[i];
      slot.group.visible = true;
      slot.group.position.set(c.pos[0], c.pos[1], c.pos[2]);

      const colorHex = c.foot === 'left' ? 0x2563eb : c.foot === 'right' ? 0x0d9488 : 0xd97706;
      slot.mat.color.setHex(colorHex);
      slot.mat.emissive.setHex(colorHex);

      const fx = c.force[0];
      const fy = c.force[1];
      const fz = c.force[2];
      const mag = Math.hypot(fx, fy, fz);
      if (this.overlays.contact_forces && mag > 2.0) {
        const len = Math.min(0.14 + Math.log1p(mag / 28) * 0.22, 0.72);
        this.reusableVecA.set(fx, fy, fz).normalize();
        this.reusableQuat.setFromUnitVectors(this.upY, this.reusableVecA);
        slot.shaft.visible = true;
        slot.head.visible = true;
        slot.shaft.quaternion.copy(this.reusableQuat);
        slot.shaft.scale.set(1, len, 1);
        slot.head.quaternion.copy(this.reusableQuat);
        slot.head.position.copy(this.reusableVecA).multiplyScalar(len);
      } else {
        slot.shaft.visible = false;
        slot.head.visible = false;
      }
    }

    // Perturb arrow
    const pert = frame.perturb;
    if (pert?.active && pert.force && pert.pos) {
      const fmag = Math.hypot(pert.force[0], pert.force[1], pert.force[2]);
      if (fmag > 1.0) {
        const len = Math.min(0.25 + fmag / 260, 1.1);
        this.perturbArrowGroup.visible = true;
        this.perturbArrowGroup.position.set(pert.pos[0], pert.pos[1], pert.pos[2]);
        this.reusableVecA.set(pert.force[0], pert.force[1], pert.force[2]).normalize();
        this.reusableQuat.setFromUnitVectors(this.upY, this.reusableVecA);
        this.perturbShaft.quaternion.copy(this.reusableQuat);
        this.perturbShaft.scale.set(1.3, len, 1.3);
        this.perturbHead.quaternion.copy(this.reusableQuat);
        this.perturbHead.position.copy(this.reusableVecA).multiplyScalar(len);
      } else {
        this.perturbArrowGroup.visible = false;
      }
    } else {
      this.perturbArrowGroup.visible = false;
    }

    // Joint axes
    if (this.overlays.joint_axes && frame.joint_states) {
      this.updateJointAxes(frame.joint_states);
    } else {
      this.jointAxisGroup.visible = false;
    }
  }

  public highlightBody(bodyId: number | null): void {
    // Restore previous
    this.originalEmissive.forEach((orig, mesh) => {
      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (mat.emissive) {
        mat.emissive.copy(orig);
        mat.emissiveIntensity = 0;
      }
    });
    this.originalEmissive.clear();
    this.selectedBodyId = bodyId;

    if (bodyId === null) return;
    for (const mesh of this.visualPickTargets) {
      if (mesh.userData.body_id === bodyId) {
        const mat = mesh.material as THREE.MeshStandardMaterial;
        if (mat.emissive) {
          this.originalEmissive.set(mesh, mat.emissive.clone());
          mat.emissive.setHex(0x2563eb);
          mat.emissiveIntensity = 0.34;
        }
      }
    }
  }

  public dispose(): void {
    this.disposed = true;
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener('pointerdown', this.handlePointerDown);
    window.removeEventListener('pointermove', this.handlePointerMove);
    window.removeEventListener('pointerup', this.handlePointerUp);
    this.clearSceneMeshes();
    const disposedGeos = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();
    const disposeObj = (obj: THREE.Object3D) => {
      const geo = (obj as THREE.Mesh).geometry;
      if (geo && !disposedGeos.has(geo)) {
        geo.dispose();
        disposedGeos.add(geo);
      }
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        for (const m of mat) {
          if (m && !disposedMats.has(m)) {
            m.dispose();
            disposedMats.add(m);
          }
        }
      } else if (mat && !disposedMats.has(mat)) {
        mat.dispose();
        disposedMats.add(mat);
      }
    };
    disposeObj(this.floorMesh);
    disposeObj(this.shadowPlane);
    disposeObj(this.floorGrid);
    this.overlayGroup.traverse((child) => disposeObj(child));
    this.ghostMaterial.dispose();
    this.controls.dispose();
    this.envRT.dispose();
    this.pmrem.dispose();
    this.renderer.dispose();
    el.remove();
  }

  private clearSceneMeshes(): void {
    this.originalEmissive.clear();
    this.selectedBodyId = null;
    const disposedGeos = new Set<THREE.BufferGeometry>();
    for (const mesh of this.geomMeshes) {
      if (!mesh) continue;
      this.geomsGroup.remove(mesh);
      if (!disposedGeos.has(mesh.geometry)) {
        mesh.geometry.dispose();
        disposedGeos.add(mesh.geometry);
      }
      if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose());
      else mesh.material.dispose();
    }
    for (const gMesh of this.ghostMeshes) {
      if (!gMesh) continue;
      this.ghostGroup.remove(gMesh);
    }
    this.ghostMeshes = [];
    this.ghostGroup.visible = false;
    this.lastFollowCom = null;
    this.geomMeshes = [];
    this.geomRoles = [];
    this.visualPickTargets = [];
  }

  private updateJointAxes(
    joints: NonNullable<Frame3D['joint_states']>,
  ): void {
    this.jointAxisGroup.visible = true;
    while (this.jointAxisGroup.children.length < joints.length) {
      const geo = new THREE.CylinderGeometry(0.004, 0.004, 0.11, 8);
      const mat = new THREE.MeshBasicMaterial({ color: 0x0284c7, transparent: true, opacity: 0.78 });
      this.jointAxisGroup.add(new THREE.Mesh(geo, mat));
    }
    for (let i = 0; i < this.jointAxisGroup.children.length; i++) {
      const pin = this.jointAxisGroup.children[i] as THREE.Mesh;
      if (i >= joints.length) {
        pin.visible = false;
        continue;
      }
      const j = joints[i];
      pin.visible = true;
      pin.position.set(j.anchor[0], j.anchor[1], j.anchor[2]);
      this.reusableVecA.set(j.axis[0], j.axis[1], j.axis[2]);
      if (this.reusableVecA.lengthSq() > 1e-6) {
        this.reusableVecA.normalize();
        pin.quaternion.setFromUnitVectors(this.upY, this.reusableVecA);
      }
      const isSelected = this.selectedBodyId !== null && j.body_id === this.selectedBodyId;
      (pin.material as THREE.MeshBasicMaterial).color.setHex(isSelected ? 0xe11d48 : 0x0284c7);
      pin.scale.setScalar(isSelected ? 1.55 : 1.0);
    }
  }

  private raycastPointer(ev: PointerEvent): THREE.Intersection | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNDC.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNDC.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNDC, this.camera);
    const hits = this.raycaster.intersectObjects(this.visualPickTargets, false);
    return hits.length > 0 ? hits[0] : null;
  }

  private worldThreeToMuJoCo(v: THREE.Vector3): [number, number, number] {
    // Inverse of worldGroup.rotation.x = -pi/2: (x, y, z)_three -> (x, -z, y)_mujoco
    return [v.x, -v.z, v.y];
  }

  private handlePointerDown = (ev: PointerEvent): void => {
    if (ev.button !== 0) return;
    this.pointerDownPos = { x: ev.clientX, y: ev.clientY };

    if (this.pointerMode === 'orbit') {
      return;
    }

    const hit = this.raycastPointer(ev);
    if (!hit) return;

    const bodyName = String(hit.object.userData.body_name || '');
    const bodyId = Number(hit.object.userData.body_id ?? -1);
    const ptMj = this.worldThreeToMuJoCo(hit.point);

    if (this.pointerMode === 'throw') {
      // Launch a physics softball from camera azimuth toward clicked point height!
      const camMj = this.worldThreeToMuJoCo(this.camera.position);
      const dx = camMj[0] - ptMj[0];
      const dy = camMj[1] - ptMj[1];
      const azimuthDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
      this.callbacks.onThrowClick?.(azimuthDeg, Math.max(0.35, Math.min(1.65, ptMj[2])));
      this.highlightBody(bodyId);
      return;
    }

    this.dragging = true;
    this.dragBodyName = bodyName;
    this.dragStartX = ev.clientX;
    this.dragStartY = ev.clientY;
    this.highlightBody(bodyId);

    const camDir = new THREE.Vector3();
    this.camera.getWorldDirection(camDir);
    this.dragPlane.setFromNormalAndCoplanarPoint(camDir.negate(), hit.point);

    if (this.pointerMode === 'ik') {
      this.ikTargetSphere.visible = true;
      this.ikTargetSphere.position.set(ptMj[0], ptMj[1], ptMj[2]);
    }
  };

  private handlePointerMove = (ev: PointerEvent): void => {
    if (!this.dragging) return;
    const now = performance.now();
    if (now - this.lastDragSend < 32) return;
    this.lastDragSend = now;

    const rect = this.renderer.domElement.getBoundingClientRect();
    if (this.pointerMode === 'perturb') {
      const dx = (ev.clientX - this.dragStartX) / Math.max(rect.width, 1);
      const dy = (ev.clientY - this.dragStartY) / Math.max(rect.height, 1);
      this.callbacks.onPerturbDrag?.(dx, dy, this.dragBodyName, false);
    } else if (this.pointerMode === 'ik') {
      this.pointerNDC.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNDC.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointerNDC, this.camera);
      if (this.raycaster.ray.intersectPlane(this.dragPlane, this.reusableVecB)) {
        const ptMj = this.worldThreeToMuJoCo(this.reusableVecB);
        ptMj[2] = Math.max(0.05, Math.min(2.2, ptMj[2]));
        this.ikTargetSphere.position.set(ptMj[0], ptMj[1], ptMj[2]);
        this.callbacks.onIkDrag?.(this.dragBodyName, ptMj);
      }
    }
  };

  private handlePointerUp = (ev: PointerEvent): void => {
    if (this.dragging) {
      this.dragging = false;
      if (this.pointerMode === 'perturb') {
        this.callbacks.onPerturbDrag?.(0, 0, this.dragBodyName, true);
      } else if (this.pointerMode === 'ik') {
        this.ikTargetSphere.visible = false;
      }
      return;
    }

    // In orbit mode, distinguish clean click vs camera drag -> inspect joint/body!
    if (this.pointerMode === 'orbit') {
      const dist = Math.hypot(ev.clientX - this.pointerDownPos.x, ev.clientY - this.pointerDownPos.y);
      if (dist > 5) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      if (
        ev.clientX < rect.left ||
        ev.clientX > rect.right ||
        ev.clientY < rect.top ||
        ev.clientY > rect.bottom
      ) {
        return;
      }
      const hit = this.raycastPointer(ev);
      if (!hit) {
        this.highlightBody(null);
        this.callbacks.onPickBody?.(null);
        return;
      }
      const bodyId = Number(hit.object.userData.body_id ?? -1);
      const bodyName = String(hit.object.userData.body_name || '');
      this.highlightBody(bodyId);

      const jState = this.latestFrame?.joint_states?.find((j) => j.body_id === bodyId);
      const jSpec = this.manifest?.joints?.find((j) => j.body_id === bodyId);
      this.callbacks.onPickBody?.({
        body_id: bodyId,
        body_name: bodyName,
        joint_name: jState?.name ?? jSpec?.name,
        q: jState?.q,
        lo: jState?.lo ?? jSpec?.range?.[0],
        hi: jState?.hi ?? jSpec?.range?.[1],
        torque: jState?.torque,
        point_mujoco: this.worldThreeToMuJoCo(hit.point),
      });
    }
  };

  private handleResize(): void {
    const w = Math.max(this.container.clientWidth, 160);
    const h = Math.max(this.container.clientHeight, 160);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.animate);

    if (this.camLerpTarget) {
      this.camLerpTarget.alpha += 0.12;
      this.camera.position.lerp(this.camLerpTarget.pos, 0.16);
      this.controls.target.lerp(this.camLerpTarget.look, 0.16);
      if (this.camLerpTarget.alpha >= 1 || this.camera.position.distanceTo(this.camLerpTarget.pos) < 0.015) {
        this.camera.position.copy(this.camLerpTarget.pos);
        this.controls.target.copy(this.camLerpTarget.look);
        this.camLerpTarget = null;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    this.frameCounter++;
    const now = performance.now();
    if (now - this.fpsClock >= 650) {
      const fps = Math.round((this.frameCounter * 1000) / (now - this.fpsClock));
      this.frameCounter = 0;
      this.fpsClock = now;
      this.callbacks.onFps?.(fps);
    }
  };
}
