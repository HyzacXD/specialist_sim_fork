// The seed, in the room frame (z up), and one marker per stage. Dragging a
// marker slides it on the table; shift-drag changes its height. The offset
// handed back is the stage x, y, z: the inverse of plant(), in the target's
// heading, with the finger reach taken off the height.
//
// A plain wheel scrolls the page past the view. Ctrl or Cmd with the wheel,
// or a pinch, zooms, between NEAREST and FARTHEST from the orbit target, so
// the room can neither swallow the camera nor fall behind the far plane.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const OPEN = 0x7ec8e3;
const SHUT = 0xe25b2a;
const SELECTED = 0xffd7a8;
const NEAREST = 0.12;
const FARTHEST = 5;
const REFRAME = 0.25;

export function mount(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x141412);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.85));
  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  scene.add(key, key.target);

  const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 4 * FARTHEST);
  camera.up.set(0, 0, 1);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.minDistance = NEAREST;
  orbit.maxDistance = FARTHEST;
  orbit.zoomSpeed = 0.8;
  orbit.zoomToCursor = true;
  orbit.enableZoom = false;
  const home = new THREE.Vector3();

  const room = new THREE.Group();
  const marks = new THREE.Group();
  scene.add(room, marks);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const plane = new THREE.Plane();
  const hitPoint = new THREE.Vector3();
  const grabbed = new THREE.Vector3();

  let reach = 0;
  let framed = false;
  let labels = true;
  let last = null;
  let markers = [];
  let meshes = [];
  let paths = [];
  let dragging = null;
  let vertical = false;
  let onSelect = () => {};
  let onMove = () => {};
  let onDrop = () => {};
  let film = null;
  let filmAt = -1;
  let playing = false;
  let playFrom = 0;
  let onFrame = () => {};
  const projected = new THREE.Vector3();

  const overlay = document.createElement("div");
  overlay.className = "marker-labels";
  container.appendChild(overlay);
  const zoomTip = document.createElement("div");
  zoomTip.className = "view-tip";
  zoomTip.textContent = "Ctrl + scroll to zoom";
  container.appendChild(zoomTip);
  let tipTimer = 0;
  const lost = document.createElement("div");
  lost.className = "view-lost";
  lost.textContent = "The 3D view lost its GPU context. It comes back by itself, or press Refresh room.";
  lost.hidden = true;
  container.appendChild(lost);

  function frameAt(focus) {
    orbit.target.copy(focus);
    camera.position.set(focus.x - 0.15, focus.y - 1.25, focus.z + 0.9);
    camera.lookAt(focus);
    orbit.update();
  }

  function zoomBy(factor) {
    const offset = camera.position.clone().sub(orbit.target);
    const length = THREE.MathUtils.clamp(offset.length() * factor, NEAREST, FARTHEST);
    camera.position.copy(orbit.target).add(offset.setLength(length));
    orbit.update();
  }

  function centerOn(point) {
    const shift = point.clone().sub(orbit.target);
    orbit.target.add(shift);
    camera.position.add(shift);
    orbit.update();
  }

  container.addEventListener(
    "wheel",
    (event) => {
      const zoom = event.ctrlKey || event.metaKey;
      orbit.enableZoom = zoom;
      if (zoom) return;
      zoomTip.classList.add("on");
      clearTimeout(tipTimer);
      tipTimer = setTimeout(() => zoomTip.classList.remove("on"), 1100);
    },
    { capture: true, passive: true },
  );
  container.addEventListener(
    "pointerdown",
    (event) => {
      if (event.pointerType === "touch") orbit.enableZoom = true;
    },
    { capture: true },
  );

  function resize() {
    const width = container.clientWidth || 640;
    const height = container.clientHeight || 480;
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();

  function unpacked(text, Type) {
    const bytes = Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
    return new Type(bytes.buffer);
  }

  function place(object, pose, at) {
    object.position.set(pose[at], pose[at + 1], pose[at + 2]);
    object.quaternion.set(pose[at + 4], pose[at + 5], pose[at + 6], pose[at + 3]);
  }

  function creased(vertices, faces) {
    const count = faces.length / 3;
    const area = new Float32Array(3 * count);
    const unit = new Float32Array(3 * count);
    const around = Array.from({ length: vertices.length / 3 }, () => []);
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const c = new THREE.Vector3();
    const crease = Math.cos(THREE.MathUtils.degToRad(40));
    for (let face = 0; face < count; face++) {
      a.fromArray(vertices, 3 * faces[3 * face]);
      b.fromArray(vertices, 3 * faces[3 * face + 1]);
      c.fromArray(vertices, 3 * faces[3 * face + 2]);
      c.sub(b).cross(a.sub(b));
      c.toArray(area, 3 * face);
      c.normalize().toArray(unit, 3 * face);
      for (let corner = 0; corner < 3; corner++) around[faces[3 * face + corner]].push(face);
    }
    const position = new Float32Array(9 * count);
    const normal = new Float32Array(9 * count);
    for (let face = 0; face < count; face++) {
      for (let corner = 0; corner < 3; corner++) {
        const vertex = faces[3 * face + corner];
        const at = 9 * face + 3 * corner;
        position.set(vertices.subarray(3 * vertex, 3 * vertex + 3), at);
        a.set(0, 0, 0);
        for (const other of around[vertex]) {
          const dot = unit[3 * face] * unit[3 * other]
            + unit[3 * face + 1] * unit[3 * other + 1]
            + unit[3 * face + 2] * unit[3 * other + 2];
          if (dot >= crease) a.add(b.fromArray(area, 3 * other));
        }
        a.normalize().toArray(normal, at);
      }
    }
    const shape = new THREE.BufferGeometry();
    shape.setAttribute("position", new THREE.BufferAttribute(position, 3));
    shape.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
    return shape;
  }

  function dispose(group) {
    for (const child of [...group.children]) {
      child.geometry?.dispose();
      if (Array.isArray(child.material)) child.material.forEach((item) => item.dispose());
      else child.material?.dispose();
      group.remove(child);
    }
  }

  function line(color, count) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color }));
  }

  function writeLine(object, points) {
    const array = object.geometry.attributes.position.array;
    points.forEach((point, index) => {
      array[index * 3] = point.x;
      array[index * 3 + 1] = point.y;
      array[index * 3 + 2] = point.z;
    });
    object.geometry.attributes.position.needsUpdate = true;
    object.geometry.computeBoundingSphere();
  }

  function round(value) {
    return Math.round(value * 10000) / 10000;
  }

  function worldOf(marker, x, y, z) {
    if (marker.frame === "home") return new THREE.Vector3(...marker.world);
    if (marker.frame === "absolute") return new THREE.Vector3(x, y, z + reach);
    const yaw = marker.targetYaw;
    const along = Math.cos(yaw);
    const across = Math.sin(yaw);
    return new THREE.Vector3(
      marker.target[0] + x * along - y * across,
      marker.target[1] + x * across + y * along,
      marker.target[2] + z + reach,
    );
  }

  function localOf(marker) {
    const point = marker.mesh.position;
    if (marker.frame === "absolute") {
      return { x: round(point.x), y: round(point.y), z: round(point.z - reach) };
    }
    if (marker.frame === "home") return { x: 0, y: 0, z: 0 };
    const dx = point.x - marker.target[0];
    const dy = point.y - marker.target[1];
    const yaw = marker.targetYaw;
    const along = Math.cos(yaw);
    const across = Math.sin(yaw);
    return {
      x: round(along * dx + across * dy),
      y: round(-across * dx + along * dy),
      z: round(point.z - marker.target[2] - reach),
    };
  }

  function jawYaw(marker) {
    const offset = THREE.MathUtils.degToRad(marker.yawOffset || 0);
    return marker.yaw === "match" ? marker.targetYaw + offset : offset;
  }

  function paint(marker, chosen) {
    const shut = marker.opening === "shut";
    marker.mesh.material.color.setHex(chosen ? SELECTED : shut ? SHUT : OPEN);
    marker.mesh.scale.setScalar(chosen ? 1.35 : 1);
  }

  function redraw(marker) {
    const point = marker.mesh.position;
    const origin = new THREE.Vector3(...marker.target);
    writeLine(marker.stem, [origin, point]);
    const yaw = jawYaw(marker);
    const tip = point.clone();
    tip.x += Math.cos(yaw) * 0.04;
    tip.y += Math.sin(yaw) * 0.04;
    writeLine(marker.tick, [point, tip]);
    for (const path of paths) path.userData.redraw();
  }

  function show(payload) {
    last = payload;
    dispose(room);
    dispose(marks);
    overlay.replaceChildren();
    markers = [];
    meshes = [];
    paths = [];
    film = null;
    playing = false;
    marks.visible = true;
    overlay.hidden = !labels;
    reach = payload.reach || 0;
    const poses = unpacked(payload.poses, Float32Array);
    payload.geoms.forEach((geom, row) => {
      let shape;
      if (geom.kind === "box") {
        shape = new THREE.BoxGeometry(2 * geom.size[0], 2 * geom.size[1], 2 * geom.size[2]);
      } else {
        shape = creased(unpacked(geom.vertices, Float32Array), unpacked(geom.faces, Uint32Array));
      }
      const [r, g, b] = geom.color;
      const mesh = new THREE.Mesh(
        shape,
        new THREE.MeshStandardMaterial({ color: new THREE.Color(r, g, b), roughness: 0.75 }),
      );
      place(mesh, poses, 7 * row);
      room.add(mesh);
      meshes.push(mesh);
    });

    const byRun = new Map();
    for (const item of payload.markers) {
      if (item.missing) continue;
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.012, 18, 12),
        new THREE.MeshStandardMaterial({ color: OPEN, roughness: 0.4 }),
      );
      mesh.position.set(item.world[0], item.world[1], item.world[2]);
      const stem = line(0xa39e93, 2);
      const tick = line(0xffd7a8, 2);
      const marker = {
        run: item.run,
        stage: item.stage,
        name: item.name,
        mesh,
        stem,
        tick,
        target: item.target,
        targetYaw: item.targetYaw,
        yaw: item.yaw,
        yawOffset: item.yawOffset,
        frame: item.frame || "target",
        world: item.world,
        opening: item.opening,
        hand: item.hand || "right",
        lock: item.lock || "",
      };
      if (item.label && item.lock) {
        const label = document.createElement("div");
        label.className = "marker-label";
        label.textContent = item.lock;
        overlay.append(label);
        marker.labelEl = label;
      }
      mesh.userData.marker = marker;
      if (item.varied && item.sample) {
        const ghost = new THREE.Mesh(
          new THREE.SphereGeometry(0.007, 12, 8),
          new THREE.MeshStandardMaterial({ color: 0xc9a227, roughness: 0.45 }),
        );
        ghost.position.set(item.sample[0], item.sample[1], item.sample[2]);
        marks.add(ghost);
        const link = line(0xc9a227, 1);
        writeLine(link, [mesh.position.clone(), ghost.position.clone()]);
        marks.add(link);
      }
      marks.add(mesh, stem, tick);
      paint(marker, false);
      redraw(marker);
      markers.push(marker);
      if (!byRun.has(item.run)) byRun.set(item.run, []);
      byRun.get(item.run).push(marker);
    }
    for (const group of byRun.values()) {
      group.sort((a, b) => a.stage - b.stage);
      if (group.length < 2) continue;
      const path = line(group[0].hand === "left" ? 0x6cb6ff : 0xe25b2a, group.length);
      path.userData.redraw = () => writeLine(path, group.map((marker) => marker.mesh.position));
      path.userData.redraw();
      marks.add(path);
      paths.push(path);
    }

    const focus = new THREE.Vector3(...(payload.focus || [0, 0, 0]));
    key.position.set(focus.x - 0.4, focus.y + 0.3, focus.z + 1.6);
    key.target.position.copy(focus);
    if (!framed || focus.distanceTo(home) > REFRAME) {
      frameAt(focus);
      framed = true;
    }
    home.copy(focus);
    const grid = new THREE.GridHelper(1.2, 12, 0x4a453d, 0x3a362f);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(focus.x, focus.y, 0.001);
    room.add(grid);
  }

  function pinLabels() {
    const width = container.clientWidth || 1;
    const height = container.clientHeight || 1;
    for (const marker of markers) {
      if (!marker.labelEl) continue;
      projected.copy(marker.mesh.position).project(camera);
      const behind = projected.z > 1;
      marker.labelEl.hidden = behind;
      if (behind) continue;
      marker.labelEl.style.left = `${(projected.x * 0.5 + 0.5) * width}px`;
      marker.labelEl.style.top = `${(-projected.y * 0.5 + 0.5) * height}px`;
    }
  }

  function applyFrame(index) {
    if (!film || meshes.length === 0) return;
    const width = 7 * meshes.length;
    const at = index * width;
    for (let row = 0; row < meshes.length; row++) place(meshes[row], film.poses, at + 7 * row);
    filmAt = index;
    onFrame({
      index,
      caption: film.captions[index] || "",
      score: film.scores[index] || "",
      last: index >= film.times.length - 1,
    });
  }

  function play(payload, listener) {
    const count = payload.times?.length || 0;
    if (!count || payload.geoms !== meshes.length) return false;
    film = {
      times: payload.times,
      captions: payload.captions,
      scores: payload.scores,
      poses: unpacked(payload.poses, Float32Array),
    };
    onFrame = listener || (() => {});
    marks.visible = false;
    overlay.hidden = true;
    playing = true;
    playFrom = performance.now();
    applyFrame(0);
    return true;
  }

  function seek(index) {
    if (!film) return;
    playing = false;
    const next = Math.max(0, Math.min(film.times.length - 1, index));
    applyFrame(next);
  }

  function replay() {
    if (!film) return;
    playing = true;
    playFrom = performance.now();
    applyFrame(0);
  }

  function find(run, stage) {
    return markers.find((marker) => marker.run === run && marker.stage === stage);
  }

  function select(run, stage) {
    for (const marker of markers) paint(marker, marker.run === run && marker.stage === stage);
  }

  function setOffset(run, stage, x, y, z) {
    const marker = find(run, stage);
    if (!marker || marker.frame === "home") return;
    marker.mesh.position.copy(worldOf(marker, x, y, z));
    redraw(marker);
  }

  function setYaw(run, stage, yawOffset, yaw) {
    const marker = find(run, stage);
    if (!marker) return;
    marker.yawOffset = yawOffset;
    if (yaw) marker.yaw = yaw;
    redraw(marker);
  }

  function aim(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
  }

  function setPlane(marker, up) {
    const origin = marker.mesh.position;
    if (!up) {
      plane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 0, 1), origin);
      return;
    }
    const face = new THREE.Vector3();
    camera.getWorldDirection(face);
    face.z = 0;
    if (face.lengthSq() < 1e-8) face.set(0, 1, 0);
    face.normalize();
    plane.setFromNormalAndCoplanarPoint(face, origin);
  }

  const canvas = renderer.domElement;
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    aim(event);
    const hits = raycaster.intersectObjects(markers.map((marker) => marker.mesh));
    if (!hits.length) return;
    const marker = hits[0].object.userData.marker;
    select(marker.run, marker.stage);
    onSelect(marker.run, marker.stage);
    if (marker.frame === "home") return;
    dragging = marker;
    vertical = event.shiftKey;
    orbit.enabled = false;
    setPlane(marker, vertical);
    if (raycaster.ray.intersectPlane(plane, hitPoint)) grabbed.copy(marker.mesh.position).sub(hitPoint);
    else grabbed.set(0, 0, 0);
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    if (event.shiftKey !== vertical) {
      vertical = event.shiftKey;
      setPlane(dragging, vertical);
      grabbed.set(0, 0, 0);
    }
    aim(event);
    if (!raycaster.ray.intersectPlane(plane, hitPoint)) return;
    const next = hitPoint.add(grabbed);
    if (vertical) dragging.mesh.position.z = next.z;
    else {
      dragging.mesh.position.x = next.x;
      dragging.mesh.position.y = next.y;
    }
    redraw(dragging);
    onMove(dragging.run, dragging.stage, localOf(dragging));
  });
  canvas.addEventListener("pointerup", () => {
    const dropped = dragging;
    dragging = null;
    orbit.enabled = true;
    if (dropped) onDrop(dropped.run, dropped.stage, localOf(dropped));
  });
  canvas.addEventListener("dblclick", (event) => {
    aim(event);
    const hits = raycaster.intersectObjects([...markers.map((marker) => marker.mesh), ...meshes]);
    if (hits.length) centerOn(hits[0].object.userData.marker ? hits[0].object.position : hits[0].point);
  });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    lost.hidden = false;
  });
  canvas.addEventListener("webglcontextrestored", () => {
    lost.hidden = true;
    if (last) show(last);
  });

  renderer.setAnimationLoop(() => {
    if (playing && film) {
      const elapsed = (performance.now() - playFrom) / 1000;
      let index = film.times.findIndex((time) => time >= elapsed);
      if (index < 0) index = film.times.length - 1;
      if (index !== filmAt) applyFrame(index);
      if (elapsed > film.times[film.times.length - 1]) playing = false;
    }
    pinLabels();
    orbit.update();
    renderer.render(scene, camera);
  });

  return {
    show,
    select,
    setOffset,
    setYaw,
    play,
    seek,
    replay,
    zoomBy,
    resetView() {
      frameAt(home);
    },
    setLabels(on) {
      labels = on;
      if (!playing) overlay.hidden = !on;
    },
    listen(handlers) {
      onSelect = handlers.select;
      onMove = handlers.move;
      onDrop = handlers.drop || (() => {});
    },
  };
}
