// [cheesecake] Live 3D view of the arm and hand. Dragging only moves a preview, it never sends a command
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { ik, reachable } from "./kinematics.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const DEG = Math.PI / 180;
const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1), NZ = new THREE.Vector3(0, 0, -1);

// [cheesecake] MG400 joints 1-4 to the linkage parts, as in the HarvestX driver
const ARM = {
  j1: [Z, j => j[0]], j2_1: [Y, j => j[1]], j2_2: [Y, j => j[1]], j3_1: [Y, j => j[2] - j[1]],
  j3_2: [Y, j => -j[1]], j4_1: [Y, j => -j[2]], j4_2: [Y, j => j[2]], j5: [Z, j => j[3]],
};
// [cheesecake] Hand position 0-1000 to radians, limits from BrainCo's model
// [cheesecake] The real thumb leans forward when open, same value as THUMB_REST in armview.py
const thumbBend = p => (0.5 + 0.5 * p[0]) * 1.03;
const HAND = {
  thumb_proximal: [X, thumbBend], thumb_distal: [X, thumbBend], thumb_metacarpal: [NZ, p => p[1] * 1.57],
};
["index", "middle", "ring", "pinky"].forEach((f, i) => {
  HAND[f + "_proximal"] = [Y, p => p[i + 2] * 1.41];
  HAND[f + "_distal"] = [Y, p => p[i + 2] * 1.41 * 1.155];
});
// [cheesecake] Hand axes on the arm: fingers forward, thumb up, palm to the robot's left
const SIDEWAYS = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(Y, Z, X));
const FLANGE = -0.084;
const PADS = ["thumb", "index", "middle", "ring", "pinky"];

export class Robot3D {
  constructor(host) {
    this.host = host;
    this.angle = {}; this.goal = {}; this.nodes = {}; this.pads = []; this.data = null; this.dirty = true;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.01, 10);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.prepend(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.minDistance = 0.12; this.controls.maxDistance = 3;
    this.controls.addEventListener("change", () => { this.dirty = true; });
    this._stage();
    this.view("robot");
    new ResizeObserver(() => this._resize()).observe(host);
    this._resize();
  }

  async load(url) {
    const { scene } = await new GLTFLoader().loadAsync(url);
    // [cheesecake] The model is Z up in metres, three.js is Y up
    scene.rotation.x = -Math.PI / 2;
    this.scene.add(scene);
    scene.traverse(o => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
    for (const name of [...Object.keys(ARM), ...Object.keys(HAND)]) {
      const node = scene.getObjectByName(name);
      if (!node) throw new Error("Part missing: " + name);
      this.nodes[name] = { node, rest: node.quaternion.clone() };
      this.angle[name] = 0;
    }
    this.hand = scene.getObjectByName("hand");
    this.arm_end = scene.getObjectByName("link5");
    this.arm_end.add(this.hand);
    this._cup(scene.getObjectByName("j5"));
    this.setMount(this.mount || { forward: 34, side: 0, up: 62, tilt: 0, turn: 0, roll: 0 });
    this.root = scene;
    this.pads = PADS.map(f => {
      const pad = scene.getObjectByName(f + "_touch_pad");
      pad.material = pad.material.clone();
      return { pad, plain: pad.material.color.clone() };
    });
    if (this.data) { this.update(...this.data); Object.assign(this.angle, this.goal); }
    this._apply();
    this.view("robot");
    this.last = performance.now();
    this.renderer.setAnimationLoop(t => this._frame(t));
  }

  // [cheesecake] joints: arm degrees or null, positions: hand 0-1000 or null, touch: newtons or null
  update(joints, positions, touch, limit) {
    this.data = [joints, positions, touch, limit];
    if (joints) for (const k in ARM) this.goal[k] = ARM[k][1](joints) * DEG;
    if (positions) { const p = positions.map(v => v / 1000); for (const k in HAND) this.goal[k] = HAND[k][1](p); }
    this.pads.forEach(({ pad, plain }, i) => {
      const f = touch ? touch[i].force : 0, m = pad.material;
      if (f > 1.5 * limit) m.color.set("#e0242b");
      else m.color.copy(plain).lerp(new THREE.Color("#1f6fe5"), Math.min(1, f / limit));
      m.emissive.copy(m.color).multiplyScalar(f > 0.02 ? 0.35 : 0);
    });
    this.dirty = true;
  }

  // [cheesecake] Wrist centre from the flange face in mm, then degrees
  setMount(m) {
    this.mount = { ...m };
    if (!this.arm_end) return;
    const f = m.forward / 1000;
    if (this.ghost) this.setPreview(null);
    this.hand.position.set(f, m.side / 1000, FLANGE + m.up / 1000);
    this.hand.quaternion.setFromEuler(new THREE.Euler(m.roll * DEG, m.tilt * DEG, m.turn * DEG, "ZYX")).multiply(SIDEWAYS);
    this._bracket(f);
    this.dirty = true;
  }

  // [cheesecake] Printed bracket, shape read off a photo. Its front follows the wrist
  _bracket(front) {
    if (this.bracket) { this.arm_end.remove(this.bracket); this.bracket.geometry.dispose(); }
    const s = new THREE.Shape(), step = Math.max(0.0235, front - 0.009);
    s.moveTo(-0.0225, 0.0125); s.lineTo(step, 0.0125); s.lineTo(step, -0.024); s.lineTo(front, -0.028);
    s.lineTo(front, -0.062); s.lineTo(0.0225, -0.062); s.quadraticCurveTo(0.012, -0.024, -0.0225, -0.022);
    const g = new THREE.ExtrudeGeometry(s, { depth: 0.048, bevelEnabled: true, bevelSize: 0.0012, bevelThickness: 0.0012, bevelSegments: 2, curveSegments: 20 });
    // [cheesecake] Drawn in X-Y, stood up into X-Z and centred
    g.rotateX(Math.PI / 2); g.translate(0, 0.024, 0);
    this.bracketpaint ||= new THREE.MeshStandardMaterial({ color: "#f2f2ee", roughness: 0.65 });
    this.bracket = new THREE.Mesh(g, this.bracketpaint);
    this.bracket.castShadow = this.bracket.receiveShadow = true;
    this.arm_end.add(this.bracket);
  }

  // [cheesecake] Drag the arm, or the arrows, to choose a pose. changed(pose or null, note) reports it
  enableDrag(workspace, changed) {
    this.workspace = workspace; this.changed = changed;
    // [cheesecake] The model has no normals, without flatShading it comes out black
    const paint = new THREE.MeshStandardMaterial({ color: "#1f6fe5", flatShading: true, transparent: true, opacity: 0.45, depthWrite: false });
    this.ghost = this.root.clone(true);
    this.ghost.traverse(o => { if (o.isMesh) { o.material = paint; o.castShadow = o.receiveShadow = false; } });
    this.ghost.visible = false;
    this.scene.add(this.ghost);
    this.ghostNodes = Object.fromEntries(Object.keys(this.nodes).map(k => [k, { node: this.ghost.getObjectByName(k), rest: this.nodes[k].rest }]));
    this.handle = new THREE.Object3D();
    this.arrows = new TransformControls(this.camera, this.renderer.domElement);
    this.arrows.size = 0.7;
    this.arrows.attach(this.handle);
    this.scene.add(this.handle, this.arrows);
    this.arrows.addEventListener("change", () => { this.dirty = true; });
    this.arrows.addEventListener("dragging-changed", e => {
      this.controls.enabled = !e.value;
      if (e.value) this._startDrag(this.handle.position);
      else this._place();
    });
    this.arrows.addEventListener("objectChange", () => this._dragTo(this.handle.position));

    const ray = new THREE.Raycaster(), plane = new THREE.Plane(), at = new THREE.Vector3(), canvas = this.renderer.domElement;
    const aim = e => {
      const r = canvas.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), this.camera);
    };
    const arm = e => {
      aim(e);
      const hit = ray.intersectObjects(this.ghost.visible ? [this.ghost, this.root] : [this.root], true)[0];
      return hit && !/^(base|link1)_/.test(hit.object.name) ? hit : null;
    };
    let grabbed = null;
    // [cheesecake] Capture on the parent runs before the orbit controls
    this.host.addEventListener("pointerdown", e => {
      if (e.target !== canvas || e.button !== 0 || this.arrows.axis || !this.pose) return;
      const hit = arm(e);
      if (!hit) return;
      grabbed = e.pointerId;
      this.controls.enabled = this.arrows.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      plane.setFromNormalAndCoplanarPoint(this.camera.getWorldDirection(new THREE.Vector3()), hit.point);
      this._startDrag(hit.point);
    }, true);
    canvas.addEventListener("pointermove", e => {
      if (e.pointerId === grabbed) { aim(e); if (ray.ray.intersectPlane(plane, at)) this._dragTo(at); }
      else if (!e.buttons) canvas.style.cursor = this.arrows.axis || arm(e) ? "move" : "";
    });
    const drop = e => {
      if (e.pointerId !== grabbed) return;
      grabbed = null;
      this.controls.enabled = this.arrows.enabled = true;
      this._place();
    };
    canvas.addEventListener("pointerup", drop);
    canvas.addEventListener("pointercancel", drop);
    this._place();
  }

  // [cheesecake] The arm's real pose: x, y, z in mm and turn in degrees
  setPose(pose) {
    if (this.pose && pose && pose.every((v, i) => Math.abs(v - this.pose[i]) < 0.05)) return;
    this.pose = pose;
    if (this.arrows && !this.preview) this._place();
  }

  // [cheesecake] Returns a problem as text, or ""
  setPreview(pose) {
    const joints = pose && ik(...pose);
    const bad = !pose ? "" : !joints || !reachable(...pose) ? "The arm cannot reach there" : ["x", "y", "z"].filter((a, i) => pose[i] < this.workspace[a][0] || pose[i] > this.workspace[a][1]).map(a => `${a.toUpperCase()} must be ${this.workspace[a][0]} to ${this.workspace[a][1]} mm`).join(", ");
    if (bad) return bad;
    this.preview = pose;
    if (!this.ghost) return "";
    this.ghost.visible = !!pose;
    if (pose) {
      const angle = { ...this.angle };
      for (const k in ARM) angle[k] = ARM[k][1](joints) * DEG;
      this._apply(this.ghostNodes, angle);
    }
    this._place();
    return "";
  }

  // [cheesecake] Planned moves on the see-through arm, hand closed 0 to 1. null hides it unless a drag preview has it
  setMove(pose, closed, thumb, fingers) {
    if (!this.ghost) return;
    this.dirty = true;
    if (!pose) { this.ghost.visible = !!this.preview; return; }
    const joints = ik(...pose);
    if (!joints) return;
    const angle = { ...this.angle }, p = fingers ? fingers.map(v => v / 1000) : [closed, thumb / 1000, closed, closed, closed, closed];
    for (const k in ARM) angle[k] = ARM[k][1](joints) * DEG;
    for (const k in HAND) angle[k] = HAND[k][1](p);
    this.ghost.visible = true;
    this._apply(this.ghostNodes, angle);
  }

  _place() {
    const nodes = this.preview ? this.ghostNodes : this.nodes;
    const busy = this.arrows.dragging;
    this.arrows.visible = !!this.pose;
    this.scene.updateMatrixWorld(true);
    if (!busy) nodes.j5.node.getWorldPosition(this.handle.position);
    this.dirty = true;
  }

  _startDrag(point) {
    this.grab = { point: point.clone(), pose: [...(this.preview || this.pose)] };
    // [cheesecake] An arm outside its work area starts from the nearest edge
    ["x", "y", "z"].forEach((a, i) => { this.grab.pose[i] = Math.min(this.workspace[a][1], Math.max(this.workspace[a][0], this.grab.pose[i])); });
  }

  _dragTo(point) {
    const d = point.clone().sub(this.grab.point).multiplyScalar(1000), box = this.workspace, p = this.grab.pose;
    const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));
    const want = [p[0] + d.x, p[1] - d.z, p[2] + d.y];
    const pose = [clamp(want[0], box.x), clamp(want[1], box.y), clamp(want[2], box.z), p[3]].map(v => Math.round(v * 10) / 10);
    const problem = this.setPreview(pose);
    const edge = ["x", "y", "z"].some((a, i) => Math.abs(want[i] - pose[i]) > 1);
    this.changed(this.preview, problem || (edge ? "At the edge of the work area" : ""));
  }

  // [cheesecake] The fixed setup: marked item area, camera and bin. Sizes in mm, robot X-Y, height from the table
  setSetup(setup) {
    if (this.setup) this.scene.remove(this.setup);
    const g = this.setup = new THREE.Group();
    const spots = Object.values(setup.markers), xs = spots.map(p => p[0]), ys = spots.map(p => p[1]);
    const lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
    this._block(g, [hi[0] - lo[0], hi[1] - lo[1], 1], [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.5], "#cfe0f7");
    for (const [id, p] of setup.markerless ? [] : Object.entries(setup.markers)) {
      this._block(g, [setup.marker_size + 20, setup.marker_size + 20, 1], [p[0], p[1], 1], "#ffffff");
      this._block(g, [setup.marker_size, setup.marker_size, 1], [p[0], p[1], 1.6], "#17181a");
      this._label(g, id, [p[0], p[1], 14], 26);
    }
    if (setup.reach && setup.reach.length) {
      const edge = [...setup.reach, setup.reach[0]].map(p => new THREE.Vector3(p[0] / 1000, 0.003, -p[1] / 1000));
      g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(edge), new THREE.LineBasicMaterial({ color: "#2f9e44" })));
    }
    const [cx, cy, cz] = setup.camera, [bx, by] = setup.bin;
    this._block(g, [32, 90, 28], [cx, cy, cz], "#26282c");
    this._block(g, [14, 14, 12], [cx, cy, cz - 12], "#6b7077");
    this._block(g, [24, 24, cz + 40], [cx + 230, cy, 0], "#a9acb1");
    this._block(g, [230, 18, 18], [cx + 115, cy, cz + 28], "#a9acb1");
    for (const [w, d, x, y] of [[150, 6, 0, 72], [150, 6, 0, -72], [6, 150, 72, 0], [6, 150, -72, 0]]) this._block(g, [w, d, 60], [bx + x, by + y, 0], "#8a9099");
    this.table_z = setup.table_z;
    this.scene.add(g);
    this.dirty = true;
  }

  // [cheesecake] Scanned items as blocks or cylinders: {id, label, at, size, round} in robot coordinates
  setItems(items) {
    const key = JSON.stringify(items);
    if (key === this.itemsKey) return;
    this.itemsKey = key;
    if (this.items) this.scene.remove(this.items);
    this.items = new THREE.Group();
    for (const i of items) {
      const h = Math.max(5, i.at[2] - this.table_z);
      this._block(this.items, [i.size[0], i.size[1], h], [i.at[0], i.at[1], 0], "#f0a92e", i.round);
      this._label(this.items, `#${i.id} ${i.label}`, [i.at[0], i.at[1], h + 25], 34);
    }
    this.scene.add(this.items);
    this.dirty = true;
  }

  // [cheesecake] Planned wrist path, and mapped things without a name, in robot coordinates
  setPlan({ path, things }) {
    const key = JSON.stringify([path, things]);
    if (key === this.planKey) return;
    this.planKey = key;
    if (this.plan) this.scene.remove(this.plan);
    this.plan = new THREE.Group();
    for (const t of things) {
      const h = Math.max(5, t.at[2] - this.table_z);
      const color = t.state === "blocking" ? "#e0242b" : t.state === "ignored" ? "#d8dade" : "#8b8f96";
      this._block(this.plan, [t.size[0], t.size[1], h], [t.at[0], t.at[1], 0], color, t.round);
      if (!t.part) this._label(this.plan, t.label, [t.at[0], t.at[1], h + 25], 34);
    }
    if (path.length) {
      const line = new THREE.CatmullRomCurve3(path.map(p => new THREE.Vector3(p[0] / 1000, (p[2] - this.table_z) / 1000, -p[1] / 1000)), false, "catmullrom", 0);
      this.plan.add(new THREE.Mesh(new THREE.TubeGeometry(line, path.length * 3, 0.004, 8), new THREE.MeshBasicMaterial({ color: "#1f6fe5" })));
    }
    this.scene.add(this.plan);
    this.dirty = true;
  }

  _block(host, [w, d, h], [x, y, z], color, round) {
    const r = (w + d) / 4000, shape = round ? new THREE.CylinderGeometry(r, r, h / 1000, 40) : new THREE.BoxGeometry(w / 1000, h / 1000, d / 1000);
    const m = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color, roughness: 0.8 }));
    m.position.set(x / 1000, (z + h / 2) / 1000, -y / 1000);
    m.castShadow = h > 5; m.receiveShadow = true;
    host.add(m);
  }

  _label(host, text, [x, y, z], height) {
    const c = document.createElement("canvas"), g = c.getContext("2d"), font = "600 44px system-ui, sans-serif";
    g.font = font;
    c.width = Math.ceil(g.measureText(text).width) + 28; c.height = 60;
    g.font = font; g.fillStyle = "rgba(20,22,25,.85)"; g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = "#fff"; g.textBaseline = "middle"; g.fillText(text, 14, 32);
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
    s.material.map.colorSpace = THREE.SRGBColorSpace;
    s.scale.set(height / 1000 * c.width / c.height, height / 1000, 1);
    s.position.set(x / 1000, z / 1000, -y / 1000);
    host.add(s);
  }

  _cup(flange) {
    const add = (r1, r2, h, z, color, metalness) => {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(r1, r2, h, 28), new THREE.MeshStandardMaterial({ color, metalness, roughness: 0.45 }));
      m.rotation.x = Math.PI / 2; m.position.z = z; m.castShadow = true;
      flange.add(m);
    };
    add(0.0065, 0.0065, 0.02, -0.01, "#c3c6cc", 0.5);
    add(0.004, 0.009, 0.008, -0.024, "#1b1c1e", 0);
  }

  view(name) {
    const look = new THREE.Vector3(0.14, 0.24, 0), from = new THREE.Vector3(0.5, 0.3, 0.78);
    if (name === "area") { look.set(0.3, 0.12, 0); from.set(-0.35, 0.95, 1.05); }
    if (name === "top") from.set(0, 1.35, 0.001);
    if (name === "hand" && this.hand) {
      this.scene.updateMatrixWorld(true);
      this.hand.localToWorld(look.set(0.02, 0, 0.09));
      // [cheesecake] Look at the palm, wherever the arm has turned it
      from.copy(this.hand.localToWorld(new THREE.Vector3(0.36, 0.2, 0.05)).sub(look));
    }
    this.controls.target.copy(look);
    this.camera.position.copy(look).add(from);
    this.controls.update();
    this.dirty = true;
  }

  _stage() {
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x9a98a0, 2.2));
    const key = new THREE.DirectionalLight(0xfffaf2, 2.2);
    key.position.set(0.7, 1.4, 0.9); key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024); key.shadow.normalBias = 0.002; key.shadow.radius = 4;
    Object.assign(key.shadow.camera, { left: -0.7, right: 0.7, top: 0.7, bottom: -0.7, near: 0.2, far: 3 });
    const rim = new THREE.DirectionalLight(0xcfd8ff, 1.2);
    rim.position.set(-0.8, 0.8, -1);
    this.scene.add(key, rim);
    // [cheesecake] See-through, so parts below table level still show
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.6), new THREE.MeshStandardMaterial({ roughness: 1, transparent: true, opacity: 0.75, depthWrite: false }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true;
    this.scene.add(floor);
    let grid;
    const dark = matchMedia("(prefers-color-scheme: dark)");
    const theme = () => {
      this.scene.background = new THREE.Color(dark.matches ? "#1a1c20" : "#e9e9ec");
      floor.material.color.set(dark.matches ? "#2a2d33" : "#f3f3f5");
      if (grid) this.scene.remove(grid);
      // [cheesecake] 100 mm squares
      grid = new THREE.GridHelper(1.6, 16, dark.matches ? 0x5a5f69 : 0xa5a8b0, dark.matches ? 0x3a3e46 : 0xd2d4d9);
      grid.position.y = 0.0008;
      this.scene.add(grid);
      this.dirty = true;
    };
    dark.addEventListener("change", theme);
    theme();
  }

  _resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.renderer.render(this.scene, this.camera);
  }

  _apply(nodes = this.nodes, angle = this.angle) {
    const q = new THREE.Quaternion();
    for (const k in nodes) {
      const { node, rest } = nodes[k];
      node.quaternion.copy(rest).multiply(q.setFromAxisAngle((ARM[k] || HAND[k])[0], angle[k]));
    }
  }

  _frame(t) {
    if (document.hidden || !this.host.clientWidth) { this.last = t; return; }
    // [cheesecake] Smooths the 4 readings a second; draws only when something changed
    const mix = 1 - Math.exp(-(t - this.last) / 80);
    this.last = t;
    let moved = false;
    for (const k in this.goal) {
      const d = this.goal[k] - this.angle[k];
      if (!d) continue;
      this.angle[k] = Math.abs(d) < 1e-4 ? this.goal[k] : this.angle[k] + d * mix;
      moved = true;
    }
    if (moved) { this._apply(); if (this.arrows && !this.preview) this._place(); }
    if (moved || this.dirty) { this.dirty = false; this.renderer.render(this.scene, this.camera); }
  }
}
