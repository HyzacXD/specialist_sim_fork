import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

// ---------------------------------------------------------------- constants
const TOP = 0.70, DESK = [0.60, 1.20], THICK = 0.025;
// The sim's 2x4, tray and AkroBins. Lengths match sort_lego.measures.
const BRICK = [0.03175, 0.015875, 0.011375], BRICK_MASS = 0.0023;
const BRICK_FRICTION = [0.8, 0.005, 0.0001];
const BRICK_RGBA = { red: [0.74, 0.11, 0.09, 1], blue: [0.03, 0.33, 0.75, 1] };
const TRAY_HALF = [0.145, 0.185, 0.0075], TRAY_RGBA = [0.24, 0.24, 0.25, 1];
const BIN_HALF = [0.06895, 0.05235, 0.0381];
const BIN_RGBA = { red: [0.74, 0.16, 0.17, 1], blue: [0.06, 0.19, 0.75, 1] };
const BIN_POS = { red: [0.23105, -0.0565, 0], blue: [0.23105, 0.0565, 0] };
const ARM_LINKS = [
  ['base_link', 'base.stl'], ['shoulder_link', 'shoulder.stl'], ['upper_arm_link', 'upperarm.stl'],
  ['forearm_link', 'forearm.stl'], ['wrist_1_link', 'wrist1.stl'], ['wrist_2_link', 'wrist2.stl'],
  ['wrist_3_link', 'wrist3.stl'],
];
const DRAFT_KEY = 'taskeditor.draft.v1';
const NAME_RE = /^[a-z][a-z0-9_]*$/;
const $ = (s, r = document) => r.querySelector(s);

// ---------------------------------------------------------------- utilities
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, '');
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) e.append(c);
  return e;
}
const clone = (o) => JSON.parse(JSON.stringify(o));
const rnd = (v, d = 5) => +Number(v).toFixed(d);

function toast(msg, bad = false) {
  const t = el('div', { class: 'toast' + (bad ? ' bad' : '') }, String(msg));
  $('#toasts').append(t);
  setTimeout(() => t.remove(), bad ? 6000 : 3000);
}

async function api(path, body, quiet = false) {
  try {
    const opt = body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    };
    const r = await fetch(path, opt);
    const text = await r.text();
    let data;
    try { data = JSON.parse(text); } catch { data = null; }
    if (!r.ok && !data) throw new Error(`HTTP ${r.status}: ${text.slice(0, 200)}`);
    return data;
  } catch (e) {
    if (!quiet) toast(`Backend: ${e.message || e}`, true);
    return null;
  }
}

// ---------------------------------------------------------------- spec model
const DEFAULT_LIGHTING = { key: [0.3, -0.4, 1.2], key_diffuse: 0.7, fill: [-0.3, 0.4, 0.8], fill_diffuse: 0.3, ambient: 0.3 };

function makeFixture(o = {}) {
  return {
    name: o.name || 'pad', shape: o.shape || 'box',
    pos: (o.pos || [0, 0, 0.0002]).slice(), yaw: o.yaw || 0,
    size: (o.size || [0.013, 0.013, 0.0002]).slice(),
    rgba: (o.rgba || [0.15, 0.32, 0.70, 1]).slice(), collide: o.collide ?? false,
    part: o.part || null, color: o.color || null, scale: o.scale ?? 1,
  };
}
function makeObject(o = {}) {
  const sp = o.spawn || {};
  return {
    name: o.name || 'cube', shape: o.shape || 'box',
    size: (o.size || [0.015, 0.015, 0.015]).slice(),
    rgba: (o.rgba || [0.75, 0.12, 0.10, 1]).slice(), mass: o.mass ?? 0.012,
    friction: o.friction ?? null,
    part: o.part || null, color: o.color || null, scale: o.scale ?? 1,
    spawn: {
      center: (sp.center || [0, 0]).slice(), extent: (sp.extent || [0.2, 0.2]).slice(),
      yaw: sp.yaw ?? true, clear: sp.clear ?? 0.01,
    },
  };
}
function syncPart(it) {
  const scale = it.scale || 1;
  if (it.part === 'brick') {
    it.shape = 'box';
    it.size = BRICK.map((v) => (v / 2) * scale);
    it.rgba = BRICK_RGBA[it.color || 'red'].slice();
    it.mass = BRICK_MASS * scale ** 3;
    it.friction = BRICK_FRICTION.slice();
  } else if (it.part === 'bin') {
    it.shape = 'box';
    it.size = BIN_HALF.map((v) => v * scale);
    it.rgba = BIN_RGBA[it.color || 'red'].slice();
    it.collide = true;
    it.pos[2] = 0;
  } else if (it.part === 'tray') {
    it.shape = 'box';
    it.rgba = TRAY_RGBA.slice();
    it.collide = true;
    it.pos[2] = 0;
  }
}
function makeGoal(o = {}) {
  return { object: o.object ?? '', target: o.target ?? '', margin: o.margin ?? 0.01, released: o.released ?? true };
}
function blankSpec() {
  return normalize({
    module: 'my_task', class_name: 'MyTask', doc: 'Carry the cube onto the pad.',
    fixtures: [makeFixture({ name: 'pad' })], objects: [makeObject({ name: 'cube' })],
    goals: [makeGoal({ object: 'cube', target: 'pad' })],
  });
}
function normalize(s) {
  s = s || {};
  const h = s.hands || {};
  const f = s.fail || {};
  return {
    version: 1,
    module: s.module ?? 'my_task',
    class_name: s.class_name ?? 'MyTask',
    doc: s.doc ?? '',
    dwell: s.dwell ?? 0.5,
    focus: (s.focus || [0, 0, 0]).slice(0, 3),
    lighting: s.lighting ? { ...clone(DEFAULT_LIGHTING), ...clone(s.lighting) } : null,
    hands: {
      home_across: h.home_across ?? 0.16, home_over_desk: h.home_over_desk ?? 0.18,
      jitter: h.jitter ?? 0.02, tilt: h.tilt ?? 0.1745,
    },
    embodiment: s.embodiment === 'ur5' ? 'ur5' : 'floating',
    fixtures: (s.fixtures || []).map((x) => { const it = makeFixture(clone(x)); if (it.part) syncPart(it); return it; }),
    objects: (s.objects || []).map((x) => { const it = makeObject(clone(x)); if (it.part) syncPart(it); return it; }),
    goals: (s.goals || []).map((x) => makeGoal(clone(x))),
    fail: { fallen: f.fallen ?? true, touch: clone(f.touch || {}) },
  };
}
// Serialization: pad cylinder / sphere sizes with zeros so the JSON is exactly the schema.
function serialize() {
  const s = clone(spec);
  for (const it of [...s.fixtures, ...s.objects]) {
    const z = it.size;
    if (it.shape === 'cylinder') it.size = [z[0], z[1], 0];
    else if (it.shape === 'sphere') it.size = [z[0], 0, 0];
    if (!it.part) { delete it.part; delete it.color; delete it.scale; }
  }
  return s;
}

function halfHeight(it) {
  return it.shape === 'box' ? it.size[2] : it.shape === 'cylinder' ? it.size[1] : it.size[0];
}
function allNames() { return [...spec.fixtures, ...spec.objects].map((x) => x.name); }
function uniqueName(prefix) {
  const used = new Set(allNames());
  let n = 1;
  while (used.has(`${prefix}_${n}`)) n++;
  return `${prefix}_${n}`;
}
function convertShape(it, shape) {
  const [a, b, c] = it.size;
  const old = it.shape;
  let r;
  if (shape === 'box') r = old === 'cylinder' ? [a, a, b] : old === 'sphere' ? [a, a, a] : [a, b, c];
  else if (shape === 'cylinder') r = old === 'box' ? [Math.max(a, b), c, 0] : old === 'sphere' ? [a, a, 0] : [a, b, 0];
  else r = [old === 'box' ? Math.min(a, b, c) : a, 0, 0];
  it.shape = shape;
  it.size = r.map((v) => rnd(v));
}

// ---------------------------------------------------------------- state
let spec = blankSpec();
let sel = { kind: null, i: -1 };
let snapOn = true;
const hist = { undo: [], redo: [], last: JSON.stringify(spec), key: null, t: 0 };

function commit(key) {
  const now = JSON.stringify(spec);
  if (now === hist.last) return;
  const t = performance.now();
  const coalesce = key && key === hist.key && t - hist.t < 1000;
  if (!coalesce) { hist.undo.push(hist.last); if (hist.undo.length > 200) hist.undo.shift(); }
  hist.last = now; hist.key = key; hist.t = t; hist.redo = [];
  updateButtons();
  try { localStorage.setItem(DRAFT_KEY, now); } catch { /* ignore */ }
}
function resetHistory() {
  hist.undo = []; hist.redo = []; hist.last = JSON.stringify(spec); hist.key = null;
  updateButtons();
  try { localStorage.setItem(DRAFT_KEY, hist.last); } catch { /* ignore */ }
}
function restore(json) {
  spec = JSON.parse(json);
  hist.last = json; hist.key = null;
  if (sel.kind && !spec[sel.kind][sel.i]) sel = { kind: null, i: -1 };
  refreshAll();
  try { localStorage.setItem(DRAFT_KEY, json); } catch { /* ignore */ }
}
function undo() { if (!hist.undo.length) return; hist.redo.push(hist.last); restore(hist.undo.pop()); updateButtons(); }
function redo() { if (!hist.redo.length) return; hist.undo.push(hist.last); restore(hist.redo.pop()); updateButtons(); }
function updateButtons() {
  $('#btnUndo').disabled = !hist.undo.length;
  $('#btnRedo').disabled = !hist.redo.length;
}

const current = () => (sel.kind ? spec[sel.kind][sel.i] : null);

// every edit goes through here
function edit(key, o = {}) {
  refreshScene();
  if (o.tree) renderTree();
  if (o.insp) renderInspector();
  if (o.settings) renderSettings();
  commit(key);
  scheduleDerive();
}
function refreshAll() {
  renderTree(); renderInspector(); renderSettings(); refreshScene(); scheduleDerive();
}
function select(kind, i) {
  sel = kind ? { kind, i } : { kind: null, i: -1 };
  renderTree(); renderInspector(); refreshScene();
}

// ---------------------------------------------------------------- form helpers
function numInput(get, set, o = {}) {
  const scale = o.scale || 1;
  const inp = el('input', { type: 'number', step: o.step ?? 0.001 });
  if (o.min != null) inp.min = o.min * scale;
  inp.value = rnd(get() * scale, o.dp ?? 4);
  inp.addEventListener('input', () => {
    const v = parseFloat(inp.value);
    if (!Number.isFinite(v)) return;
    set(v / scale);
    o.after && o.after();
  });
  inp._sync = () => { if (document.activeElement !== inp) inp.value = rnd(get() * scale, o.dp ?? 4); };
  return inp;
}
function row(label, ...kids) {
  const many = kids.length > 1;
  return el('div', { class: 'row' }, el('label', {}, label), many ? el('div', { class: 'multi' }, kids) : kids[0]);
}
function triple(label, arr, n, key, labels, o = {}) {
  const ins = [];
  for (let k = 0; k < n; k++) {
    ins.push(numInput(() => arr()[k], (v) => { arr()[k] = v; edit(key + k, o.opt || {}); }, { step: o.step, scale: o.scale, min: o.min }));
    ins[k].title = labels ? labels[k] : '';
  }
  return row(label, ...ins);
}
function textInput(get, onchange, o = {}) {
  const i = el('input', { type: 'text', value: get() });
  i.addEventListener(o.live ? 'input' : 'change', () => onchange(i.value, i));
  return i;
}
function checkbox(get, set) {
  const c = el('input', { type: 'checkbox' });
  c.checked = !!get();
  c.addEventListener('change', () => set(c.checked));
  return c;
}
function rgbaHex(rgba) {
  return '#' + rgba.slice(0, 3).map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0')).join('');
}
function colorRow(it, key) {
  const c = el('input', { type: 'color', value: rgbaHex(it.rgba) });
  c.addEventListener('input', () => {
    const h = c.value;
    for (let k = 0; k < 3; k++) it.rgba[k] = rnd(parseInt(h.slice(1 + 2 * k, 3 + 2 * k), 16) / 255, 3);
    edit(key + 'c', { tree: true });
  });
  const a = numInput(() => it.rgba[3], (v) => { it.rgba[3] = Math.min(1, Math.max(0, v)); edit(key + 'a'); }, { step: 0.05, min: 0, dp: 3 });
  a.title = 'alpha';
  return row('color / alpha', c, a);
}

// ---------------------------------------------------------------- scene tree
function renderTree() {
  const root = $('#tree');
  root.replaceChildren();
  const section = (title, kind, label, color) => {
    const body = el('div', {});
    spec[kind].forEach((it, i) => {
      const item = el('div', { class: 'item' + (sel.kind === kind && sel.i === i ? ' sel' : ''), onclick: () => select(kind, i) },
        color ? el('span', { class: 'sw', style: `background:${color(it)}` }) : null,
        el('span', { class: 'nm' }, label(it)),
        el('button', { title: 'Duplicate', onclick: (e) => { e.stopPropagation(); duplicate(kind, i); } }, 'dup'),
        el('button', { title: 'Delete', onclick: (e) => { e.stopPropagation(); remove(kind, i); } }, 'x'));
      body.append(item);
    });
    if (!spec[kind].length) body.append(el('div', { class: 'muted', style: 'padding:2px 8px' }, 'none'));
    root.append(el('div', { class: 'sec' },
      el('h3', {}, title, el('button', { title: 'Add', onclick: (e) => openAdd(kind, e) }, '+')), body));
  };
  const css = (it) => `rgba(${it.rgba.slice(0, 3).map((v) => Math.round(v * 255)).join(',')},${it.rgba[3]})`;
  section('Fixtures', 'fixtures', (it) => it.name, css);
  section('Objects', 'objects', (it) => it.name, css);
  section('Goals', 'goals', (g) => `${g.object || '?'} → ${g.target || '?'}`);
}

function closeMenus() { document.querySelectorAll('.menu').forEach((m) => m.remove()); }
function openAdd(kind, event) {
  closeMenus();
  if (kind === 'goals') { add(kind); return; }
  const choices = kind === 'fixtures'
    ? [['box', 'Box'], ['tray', 'Tray'], ['bin:red', 'Red bin'], ['bin:blue', 'Blue bin']]
    : [['box', 'Box'], ['brick:red', 'Red brick'], ['brick:blue', 'Blue brick'], ['crate', 'Green crate']];
  const menu = el('div', { class: 'menu' }, choices.map(([id, label]) =>
    el('button', { type: 'button', onclick: () => { closeMenus(); id === 'box' ? add(kind) : addPart(kind, id); } }, label)));
  const r = event.currentTarget.getBoundingClientRect();
  menu.style.left = `${r.left}px`;
  menu.style.top = `${r.bottom + 2}px`;
  document.body.append(menu);
  setTimeout(() => document.addEventListener('pointerdown', function once(e) {
    if (!menu.contains(e.target)) { closeMenus(); document.removeEventListener('pointerdown', once); }
  }), 0);
}
function addPart(kind, id) {
  const [part, color] = id.split(':');
  const n = spec[kind].length;
  const ys = [0, -0.2, 0.2, -0.4, 0.4];
  let it;
  if (part === 'tray') {
    it = makeFixture({
      name: allNames().includes('tray') ? uniqueName('tray') : 'tray',
      part: 'tray', pos: [-0.08, ys[n % ys.length], 0], yaw: 0,
      size: TRAY_HALF.slice(), rgba: TRAY_RGBA.slice(), collide: true,
    });
  } else if (part === 'bin') {
    const pos = BIN_POS[color].slice();
    const taken = allNames().includes(`${color}_bin`);
    if (taken) pos[1] += 0.12;
    it = makeFixture({
      name: taken ? uniqueName(`${color}_bin`) : `${color}_bin`,
      part: 'bin', color, pos, yaw: Math.PI, size: BIN_HALF.slice(),
      rgba: BIN_RGBA[color].slice(), collide: true, scale: 1,
    });
  } else if (part === 'crate') {
    it = makeObject({
      name: allNames().includes('crate') ? uniqueName('crate') : 'crate',
      part: 'crate', shape: 'box', size: [0.06, 0.045, 0.04],
      rgba: [0.18, 0.62, 0.28, 1], mass: 0.08,
      spawn: { center: [0, ys[n % ys.length]], extent: [0.2, 0.2], yaw: true, clear: 0.01 },
    });
  } else {
    it = makeObject({
      name: allNames().includes(`${color}_brick`) ? uniqueName(`${color}_brick`) : `${color}_brick`,
      part: 'brick', color, scale: 1,
      spawn: { center: [-0.08, ys[n % ys.length]], extent: [0.16, 0.22], yaw: true, clear: 0.004 },
    });
    syncPart(it);
  }
  if (part !== 'brick') syncPart(it);
  spec[kind].push(it);
  sel = { kind, i: spec[kind].length - 1 };
  edit('add', { tree: true, insp: true, settings: true });
}
function add(kind) {
  const n = spec[kind].length;
  const ys = [0, -0.2, 0.2, -0.4, 0.4, -0.1, 0.1];
  let it;
  if (kind === 'fixtures') {
    it = makeFixture({ name: uniqueName('box'), size: [0.03, 0.03, 0.01], pos: [0.1, ys[n % ys.length], 0.01], collide: true, rgba: [0.55, 0.55, 0.6, 1] });
  } else if (kind === 'objects') {
    it = makeObject({ name: uniqueName('box'), spawn: { center: [-0.05, ys[n % ys.length]], extent: [0.2, 0.2], yaw: true, clear: 0.01 } });
  } else {
    it = makeGoal({ object: spec.objects[0]?.name || '', target: spec.fixtures[0]?.name || '' });
  }
  spec[kind].push(it);
  sel = { kind, i: spec[kind].length - 1 };
  edit('add', { tree: true, insp: true, settings: true });
}
function duplicate(kind, i) {
  const c = clone(spec[kind][i]);
  if (kind === 'fixtures') { c.name = uniqueName(c.name.replace(/_\d+$/, '')); c.pos[0] += 0.03; c.pos[1] += 0.03; }
  else if (kind === 'objects') { c.name = uniqueName(c.name.replace(/_\d+$/, '')); c.spawn.center[0] += 0.03; c.spawn.center[1] += 0.03; }
  spec[kind].splice(i + 1, 0, c);
  sel = { kind, i: i + 1 };
  edit('dup', { tree: true, insp: true, settings: true });
}
function remove(kind, i) {
  const gone = spec[kind][i];
  spec[kind].splice(i, 1);
  if (kind === 'fixtures') spec.goals = spec.goals.filter((g) => g.target !== gone.name);
  if (kind === 'objects') {
    spec.goals = spec.goals.filter((g) => g.object !== gone.name);
    delete spec.fail.touch[gone.name];
  }
  if (sel.kind === kind) sel = sel.i === i ? { kind: null, i: -1 } : { kind, i: sel.i > i ? sel.i - 1 : sel.i };
  if (sel.kind && !spec[sel.kind][sel.i]) sel = { kind: null, i: -1 };
  edit('del', { tree: true, insp: true, settings: true });
}
function renameItem(kind, it, v, input) {
  v = v.trim();
  const old = it.name;
  if (v === old) return;
  if (!NAME_RE.test(v) || allNames().includes(v)) {
    toast(`Name must be unique and match [a-z][a-z0-9_]*: "${v}"`, true);
    input.value = old; return;
  }
  it.name = v;
  for (const g of spec.goals) {
    if (kind === 'objects' && g.object === old) g.object = v;
    if (kind === 'fixtures' && g.target === old) g.target = v;
  }
  if (kind === 'objects' && old in spec.fail.touch) {
    const t = {};
    for (const [k, val] of Object.entries(spec.fail.touch)) t[k === old ? v : k] = val;
    spec.fail.touch = t;
  }
  edit('rename' + old, { tree: true, settings: true, insp: true });
}

// ---------------------------------------------------------------- inspector
function renderInspector() {
  const box = $('#inspector');
  box.replaceChildren();
  const it = current();
  if (!it) {
    box.append(el('div', { class: 'body muted', style: 'padding:10px' }, 'Select a fixture, object or goal in the tree or the viewport.'));
    return;
  }
  const k = `${sel.kind}${sel.i}:`;
  const wrap = el('div', { style: 'padding:8px' });
  box.append(wrap);
  if (sel.kind === 'goals') {
    wrap.append(el('div', { class: 'h' }, 'Goal'));
    const sOpt = (list, cur) => {
      const s = el('select', {}, el('option', { value: '' }, '(none)'), list.map((n) => el('option', { value: n }, n)));
      s.value = cur; return s;
    };
    const so = sOpt(spec.objects.map((x) => x.name), it.object);
    so.addEventListener('change', () => { it.object = so.value; edit(k + 'o', { tree: true }); });
    const st = sOpt(spec.fixtures.map((x) => x.name), it.target);
    st.addEventListener('change', () => { it.target = st.value; edit(k + 't', { tree: true }); });
    wrap.append(row('object', so), row('target', st),
      row('margin', numInput(() => it.margin, (v) => { it.margin = v; edit(k + 'm'); }, { min: 0 })),
      row('released', checkbox(() => it.released, (v) => { it.released = v; edit(k + 'r'); })));
    return;
  }
  const isObj = sel.kind === 'objects';
  const partTitle = { brick: 'Brick', bin: 'Bin', tray: 'Tray', crate: 'Crate' }[it.part];
  wrap.append(el('div', { class: 'h' }, partTitle || (isObj ? 'Object' : 'Fixture')));
  wrap.append(row('name', textInput(() => it.name, (v, i) => renameItem(sel.kind, it, v, i))));
  if (it.part === 'brick' || it.part === 'bin') {
    const colors = el('select', {}, ['red', 'blue'].map((c) => el('option', { value: c }, c)));
    colors.value = it.color || 'red';
    colors.addEventListener('change', () => {
      it.color = colors.value; syncPart(it); edit(k + 'color', { insp: true, tree: true });
    });
    wrap.append(row('color', colors));
    wrap.append(row('scale', numInput(() => it.scale, (v) => {
      it.scale = Math.max(0.05, v); syncPart(it); edit(k + 'scale', { insp: true });
    }, { min: 0.05, step: 0.1, dp: 3 })));
    wrap.append(el('div', { class: 'muted' }, it.part === 'brick'
      ? 'A 2×4 brick, studs included. Scale grows it, and the mass with the cube.'
      : 'An AkroBin. Scale grows every length. It sits on the desk.'));
  } else if (it.part === 'crate') {
    ['half x', 'half y', 'half z'].forEach((lab, n) => {
      wrap.append(row(lab, numInput(() => it.size[n], (v) => { it.size[n] = Math.max(1e-4, v); edit(k + 'size' + n); }, { min: 0.0001, dp: 5 })));
    });
    wrap.append(el('div', { class: 'muted' }, 'Open box with a handle on each side. Half sizes are the outside.'));
  } else if (it.part === 'tray') {
    ['half x', 'half y'].forEach((lab, n) => {
      wrap.append(row(lab, numInput(() => it.size[n], (v) => { it.size[n] = Math.max(1e-4, v); edit(k + 'size' + n); }, { min: 0.0001, dp: 5 })));
    });
    wrap.append(el('div', { class: 'muted' }, 'The sorting tray. Half x and y are the outer size. It sits on the desk.'));
  } else {
    const shape = el('select', {}, ['box', 'cylinder', 'sphere'].map((s) => el('option', { value: s }, s)));
    shape.value = it.shape;
    shape.addEventListener('change', () => { convertShape(it, shape.value); edit(k + 'shape', { insp: true }); });
    wrap.append(row('shape', shape));
    const sizeLabels = {
      box: ['half x', 'half y', 'half z'], cylinder: ['radius', 'half length (z)'], sphere: ['radius'],
    }[it.shape];
    sizeLabels.forEach((lab, n) => {
      wrap.append(row(lab, numInput(() => it.size[n], (v) => { it.size[n] = Math.max(1e-4, v); edit(k + 'size' + n); }, { min: 0.0001, dp: 5 })));
    });
  }
  if (isObj) {
    wrap.append(el('div', { class: 'h' }, 'Spawn region'));
    wrap.append(triple('center x / y', () => it.spawn.center, 2, k + 'sc', ['x', 'y']));
    wrap.append(triple('extent x / y', () => it.spawn.extent, 2, k + 'se', ['full width x', 'full width y'], { min: 0 }));
    wrap.append(row('random yaw', checkbox(() => it.spawn.yaw, (v) => { it.spawn.yaw = v; edit(k + 'sy'); })));
    wrap.append(row('clear', numInput(() => it.spawn.clear, (v) => { it.spawn.clear = v; edit(k + 'cl'); }, { min: 0 })));
    wrap.append(el('div', { class: 'h' }, 'Physics'));
    wrap.append(row('mass (kg)', numInput(() => it.mass, (v) => { it.mass = Math.max(1e-5, v); edit(k + 'mass'); }, { step: 0.001, dp: 5 })));
    const fo = checkbox(() => it.friction, (v) => { it.friction = v ? [0.26, 0.005, 0.0001] : null; edit(k + 'fo', { insp: true }); });
    wrap.append(row('friction override', fo));
    if (it.friction) {
      wrap.append(triple('slide/tors/roll', () => it.friction, 3, k + 'fr', ['slide', 'torsion', 'roll'], { step: 0.001 }));
    } else {
      wrap.append(el('div', { class: 'muted', style: 'margin-left:90px' }, 'desk.FRICTION'));
    }
  } else {
    wrap.append(el('div', { class: 'h' }, 'Placement'));
    const axes = it.part === 'tray' || it.part === 'bin' ? 2 : 3;
    wrap.append(triple(axes === 2 ? 'pos x/y' : 'pos x/y/z above desk', () => it.pos, axes, k + 'pos', ['x', 'y', 'z above desk top']));
    wrap.append(row('yaw (deg)', numInput(() => it.yaw, (v) => { it.yaw = v; edit(k + 'yaw'); }, { scale: 180 / Math.PI, step: 1, dp: 2 })));
    if (!it.part) wrap.append(row('collide', checkbox(() => it.collide, (v) => { it.collide = v; edit(k + 'col'); })));
  }
  if (!it.part || it.part === 'crate') {
    wrap.append(el('div', { class: 'h' }, 'Appearance'));
    wrap.append(colorRow(it, k));
  }
  if (isObj) wrap.append(el('div', { class: 'muted', style: 'margin-top:8px' }, `Rests at z = ${rnd(TOP + halfHeight(it), 4)} m (shown at spawn centre).`));
}
// refresh numeric inputs after a 3D drag without rebuilding the DOM
function syncInspector() {
  $('#inspector').querySelectorAll('input[type=number]').forEach((i) => i._sync && i._sync());
}

// ---------------------------------------------------------------- left: task settings
function renderSettings() {
  const root = $('#settings');
  root.replaceChildren();
  const sec = (title, ...kids) => el('div', { class: 'sec' }, el('h3', {}, title), el('div', { class: 'body' }, kids));
  const num = (get, set, key, o) => numInput(get, (v) => { set(v); edit(key); }, o);

  root.append(sec('Task',
    row('module', textInput(() => spec.module, (v, i) => {
      if (!NAME_RE.test(v)) { toast('module must match [a-z][a-z0-9_]*', true); i.value = spec.module; return; }
      spec.module = v; edit('module');
    })),
    row('class_name', textInput(() => spec.class_name, (v, i) => {
      if (!/^[A-Z][A-Za-z0-9]*$/.test(v)) { toast('class_name must match [A-Z][A-Za-z0-9]*', true); i.value = spec.class_name; return; }
      spec.class_name = v; edit('class');
    })),
    row('doc', (() => {
      const t = el('textarea', { rows: 3 }); t.value = spec.doc;
      t.addEventListener('input', () => { spec.doc = t.value; edit('doc'); });
      return t;
    })()),
    row('dwell (s)', num(() => spec.dwell, (v) => { spec.dwell = v; }, 'dwell', { step: 0.1, min: 0 })),
    triple('focus x/y/z', () => spec.focus, 3, 'focus', ['x', 'y', 'z above desk top'])));

  const hd = spec.hands;
  const arms = el('select', {}, [
    el('option', { value: 'floating' }, 'Floating grippers'),
    el('option', { value: 'ur5' }, 'UR5 on the right'),
  ]);
  arms.value = spec.embodiment;
  arms.addEventListener('change', () => { spec.embodiment = arms.value; edit('arm', { settings: true }); });
  root.append(sec('Hands',
    row('arms', arms),
    el('div', { class: 'muted' }, spec.embodiment === 'ur5'
      ? 'The right gripper rides the UR5. The left waits aside. Check builds the env that way.'
      : 'Both grippers fly on their own, held at the homes below.'),
    row('home across', num(() => hd.home_across, (v) => { hd.home_across = v; }, 'ha', { min: 0 })),
    row('home over desk', num(() => hd.home_over_desk, (v) => { hd.home_over_desk = v; }, 'ho', { min: 0 })),
    row('jitter', num(() => hd.jitter, (v) => { hd.jitter = v; }, 'hj', { min: 0 })),
    row('tilt (deg)', numInput(() => hd.tilt, (v) => { hd.tilt = v; edit('ht'); }, { scale: 180 / Math.PI, step: 1, dp: 2, min: 0 }))));

  const lt = spec.lighting;
  const lbody = [row('custom', checkbox(() => lt, (v) => {
    spec.lighting = v ? clone(DEFAULT_LIGHTING) : null; edit('light', { settings: true });
  }))];
  if (lt) {
    lbody.push(triple('key', () => spec.lighting.key, 3, 'lk', null, { step: 0.1 }),
      row('key diffuse', num(() => lt.key_diffuse, (v) => { lt.key_diffuse = v; }, 'lkd', { step: 0.05 })),
      triple('fill', () => spec.lighting.fill, 3, 'lf', null, { step: 0.1 }),
      row('fill diffuse', num(() => lt.fill_diffuse, (v) => { lt.fill_diffuse = v; }, 'lfd', { step: 0.05 })),
      row('ambient', num(() => lt.ambient, (v) => { lt.ambient = v; }, 'la', { step: 0.05 })));
  } else lbody.push(el('div', { class: 'muted' }, 'Task default'));
  root.append(sec('Lighting', ...lbody));

  const touchBody = [row('fail.fallen', checkbox(() => spec.fail.fallen, (v) => { spec.fail.fallen = v; edit('fallen'); }))];
  touchBody.push(el('div', { class: 'h' }, 'fail.touch (object: geom prefixes)'));
  const entries = Object.entries(spec.fail.touch);
  const writeBack = (arr) => { spec.fail.touch = Object.fromEntries(arr); };
  entries.forEach(([obj, prefixes], n) => {
    const s = el('select', {}, spec.objects.map((o) => el('option', { value: o.name }, o.name)));
    if (!spec.objects.some((o) => o.name === obj)) s.prepend(el('option', { value: obj }, obj));
    s.value = obj;
    s.addEventListener('change', () => {
      if (entries.some(([k], m) => m !== n && k === s.value)) { toast('Already has an entry', true); s.value = obj; return; }
      entries[n][0] = s.value; writeBack(entries); edit('touchsel', { settings: true });
    });
    const t = el('input', { type: 'text', value: (prefixes || []).join(', '), placeholder: 'prefix, prefix' });
    t.addEventListener('input', () => {
      entries[n][1] = t.value.split(',').map((x) => x.trim()).filter(Boolean);
      writeBack(entries); edit('touch' + n);
    });
    touchBody.push(el('div', { class: 'touchrow' }, s, t,
      el('button', { onclick: () => { entries.splice(n, 1); writeBack(entries); edit('touchdel', { settings: true }); } }, 'x')));
  });
  touchBody.push(el('button', {
    onclick: () => {
      const free = spec.objects.find((o) => !(o.name in spec.fail.touch));
      if (!free) { toast('Every object already has an entry', true); return; }
      spec.fail.touch[free.name] = []; edit('touchadd', { settings: true });
    },
  }, '+ add'));
  root.append(sec('Fail', ...touchBody));
}

// ---------------------------------------------------------------- 3D viewport
const vp = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
vp.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
const dark = window.matchMedia('(prefers-color-scheme: dark)');
function applyTheme() { scene.background = new THREE.Color(dark.matches ? 0x0f1115 : 0xe9ecf1); }
applyTheme();
dark.addEventListener && dark.addEventListener('change', () => { applyTheme(); buildStatic(); });

function viewIso() { camera.position.set(-0.9, -0.9, TOP + 0.8); orbit.target.set(0, 0, TOP); orbit.update(); }
function viewTop() { camera.position.set(-0.01, 0, TOP + 1.6); orbit.target.set(0, 0, TOP); orbit.update(); }
viewIso();

scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(-0.5, -0.8, 2);
scene.add(sun);
const fillLight = new THREE.DirectionalLight(0xffffff, 0.5);
fillLight.position.set(1, 1, 1);
scene.add(fillLight);

const staticGroup = new THREE.Group();   // desk, floor, outline
const itemGroup = new THREE.Group();     // pickable fixtures/objects
const decorGroup = new THREE.Group();    // spawn rects, goal lines, grippers
const armGroup = new THREE.Group();      // the UR5, when the spec asks for it
scene.add(staticGroup, itemGroup, decorGroup, armGroup);
const stlLoader = new STLLoader();
const armGeo = {};
let binGeo = null, binLoading = false, armLoading = false, armPoses = null;

const tc = new TransformControls(camera, renderer.domElement);
tc.setSpace('world');
tc.setMode('translate');
scene.add(tc.getHelper());
tc.addEventListener('dragging-changed', (e) => {
  orbit.enabled = !e.value;
  if (!e.value) { refreshScene(); commit('drag'); scheduleDerive(); syncInspector(); }
});
tc.addEventListener('objectChange', () => {
  const m = tc.object;
  if (!m) return;
  const { kind, i } = m.userData;
  const it = spec[kind][i];
  if (!it) return;
  if (kind === 'objects') {
    it.spawn.center = [rnd(m.position.x), rnd(m.position.y)];
    m.position.z = TOP + halfHeight(it);
  } else if (it.part === 'tray' || it.part === 'bin') {
    m.position.z = TOP;
    it.pos = [rnd(m.position.x), rnd(m.position.y), 0];
  } else {
    m.position.z = Math.max(0, m.position.z - TOP) + TOP;
    it.pos = [rnd(m.position.x), rnd(m.position.y), rnd(m.position.z - TOP)];
  }
  buildDecor();
  syncInspector();
});

function disposeGroup(g) {
  for (const c of [...g.children]) {
    g.remove(c);
    c.traverse((o) => {
      if (o.geometry && !o.geometry.userData.shared) o.geometry.dispose();
      if (o.material) { (o.material.map) && o.material.map.dispose(); o.material.dispose(); }
    });
  }
}
function geometryFor(it) {
  const s = it.size.map((v) => Math.max(1e-4, v));
  if (it.shape === 'cylinder') return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 32).rotateX(Math.PI / 2);
  if (it.shape === 'sphere') return new THREE.SphereGeometry(s[0], 28, 18);
  return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
}
function colorOf(it) { return new THREE.Color(it.rgba[0], it.rgba[1], it.rgba[2]); }

function buildStatic() {
  disposeGroup(staticGroup);
  const grid = new THREE.GridHelper(4, 40, dark.matches ? 0x3a4150 : 0xb5bcc8, dark.matches ? 0x252a34 : 0xd2d7e0);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true; grid.material.opacity = 0.5;
  staticGroup.add(grid);
  const wood = new THREE.MeshStandardMaterial({ color: 0xb08a5c, roughness: 0.8 });
  const topM = new THREE.Mesh(new THREE.BoxGeometry(DESK[0], DESK[1], THICK), wood);
  topM.position.set(0, 0, TOP - THICK / 2);
  staticGroup.add(topM);
  const legH = 2 * (TOP / 2 - THICK), lw = 0.04; // desk.py: half-size 0.02, half-height TOP/2 - THICKNESS
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(lw, lw, legH), new THREE.MeshStandardMaterial({ color: 0x7d6444, roughness: 0.8 }));
    leg.position.set(sx * (DESK[0] / 2 - 0.05), sy * (DESK[1] / 2 - 0.05), TOP / 2);
    staticGroup.add(leg);
  }
  const hx = DESK[0] / 2, hy = DESK[1] / 2;
  const pts = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]].map(([x, y]) => new THREE.Vector3(x, y, TOP + 0.0004));
  staticGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: dark.matches ? 0xe5c07b : 0x5a4220 })));
  // operator marker: arrow at -x pointing +x
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-hx - 0.25, 0, TOP), 0.2, 0x888888, 0.05, 0.03);
  staticGroup.add(arrow);
  staticGroup.add(textSprite('operator', 0.1, new THREE.Vector3(-hx - 0.3, 0, TOP + 0.04)));
}

function textSprite(text, size, pos) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.font = 'bold 36px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillStyle = dark.matches ? '#dde1e7' : '#1d2127';
  g.fillText(text, 128, 32);
  const tex = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sp.scale.set(size * 4, size, 1);
  sp.position.copy(pos);
  sp.renderOrder = 10;
  return sp;
}

function brickMesh(it, mat) {
  const scale = it.scale || 1, rise = 0.00185 * scale, pitch = 0.008 * scale, stud = 0.00245 * scale;
  const g = new THREE.Group();
  const bodyH = Math.max(1e-4, 2 * it.size[2] - rise);
  const body = new THREE.Mesh(new THREE.BoxGeometry(2 * it.size[0], 2 * it.size[1], bodyH), mat);
  body.position.z = -rise / 2;
  g.add(body);
  const studGeo = new THREE.CylinderGeometry(stud, stud, rise, 12);
  studGeo.rotateX(Math.PI / 2);
  for (const x of [-1.5, -0.5, 0.5, 1.5]) for (const y of [-0.5, 0.5]) {
    const cap = new THREE.Mesh(studGeo.clone(), mat);
    cap.position.set(x * pitch, y * pitch, it.size[2] - rise / 2);
    g.add(cap);
  }
  studGeo.dispose();
  return g;
}
function trayMesh(it, mat) {
  const g = new THREE.Group();
  const hx = it.size[0], hy = it.size[1], rim = 0.025, lip = 0.015, floor = 0.005;
  const slab = new THREE.Mesh(new THREE.BoxGeometry(2 * hx, 2 * hy, floor), mat);
  slab.position.z = floor / 2;
  g.add(slab);
  const sides = [
    [-hx + rim / 2, 0, rim, 2 * hy], [hx - rim / 2, 0, rim, 2 * hy],
    [0, -hy + rim / 2, 2 * hx, rim], [0, hy - rim / 2, 2 * hx, rim],
  ];
  for (const [x, y, sx, sy] of sides) {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, lip), mat);
    wall.position.set(x, y, lip / 2);
    g.add(wall);
  }
  return g;
}
function binMesh(it, mat) {
  if (!binGeo) {
    if (!binLoading) {
      binLoading = true;
      stlLoader.loadAsync('/meshes/bin/akrobin.stl').then((geo) => {
        geo.userData.shared = true;
        geo.computeVertexNormals();
        binGeo = geo;
        binLoading = false;
        refreshScene();
      }).catch(() => { binLoading = false; });
    }
    const ph = new THREE.Mesh(new THREE.BoxGeometry(2 * it.size[0], 2 * it.size[1], 2 * it.size[2]), mat);
    ph.position.z = it.size[2];
    const g = new THREE.Group();
    g.add(ph);
    return g;
  }
  const mesh = new THREE.Mesh(binGeo, mat);
  mesh.scale.setScalar(it.scale || 1);
  return mesh;
}
function crateMesh(it, mat) {
  const g = new THREE.Group();
  const hx = it.size[0], hy = it.size[1], hz = it.size[2];
  const wall = Math.min(0.004, 0.25 * Math.min(hx, hy, hz));
  const add = (sx, sy, sz, x, y, z) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    mesh.position.set(x, y, z);
    g.add(mesh);
  };
  add(2 * hx, 2 * hy, wall, 0, 0, -hz + wall / 2);
  const rise = 2 * (hz - wall / 2);
  add(wall, 2 * hy, rise, -hx + wall / 2, 0, wall / 2);
  add(wall, 2 * hy, rise, hx - wall / 2, 0, wall / 2);
  add(2 * (hx - wall), wall, rise, 0, hy - wall / 2, wall / 2);
  add(2 * (hx - wall), wall, rise, 0, -(hy - wall / 2), wall / 2);
  const bar = Math.max(0.008, 0.35 * hx);
  const thick = Math.max(0.003, wall);
  const gap = 0.008;
  const height = hz - thick - wall;
  for (const sign of [1, -1]) {
    add(2 * bar, thick, thick, 0, sign * (hy + gap + thick / 2), height);
    for (const post of [-0.65 * bar, 0.65 * bar]) {
      add(thick, gap, thick, post, sign * (hy + gap / 2), height);
    }
  }
  return g;
}
function partMesh(it, mat) {
  if (it.part === 'brick') return brickMesh(it, mat);
  if (it.part === 'crate') return crateMesh(it, mat);
  if (it.part === 'tray') return trayMesh(it, mat);
  if (it.part === 'bin') return binMesh(it, mat);
  return new THREE.Mesh(geometryFor(it), mat);
}
function buildItems() {
  tc.detach();
  disposeGroup(itemGroup);
  const make = (kind, it, i) => {
    const mat = new THREE.MeshStandardMaterial({
      color: colorOf(it), roughness: 0.55, metalness: 0.05,
      transparent: it.rgba[3] < 1, opacity: it.rgba[3],
    });
    if (sel.kind === kind && sel.i === i) mat.emissive = new THREE.Color(0x665500);
    const m = partMesh(it, mat);
    const onDesk = it.part === 'tray' || it.part === 'bin';
    if (kind === 'fixtures') {
      m.position.set(it.pos[0], it.pos[1], TOP + (onDesk ? 0 : it.pos[2]));
      m.rotation.z = it.yaw;
    } else {
      m.position.set(it.spawn.center[0], it.spawn.center[1], TOP + halfHeight(it));
    }
    m.userData = { kind, i };
    if (sel.kind === kind && sel.i === i) {
      if (m.isMesh) {
        m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0xffd400 })));
      } else {
        const box = new THREE.BoxHelper(m, 0xffd400);
        box.update();
        m.add(box);
      }
    }
    itemGroup.add(m);
    return m;
  };
  spec.fixtures.forEach((it, i) => {
    const m = make('fixtures', it, i);
    if (sel.kind === 'fixtures' && sel.i === i) attach(m, it.part !== 'tray' && it.part !== 'bin');
  });
  spec.objects.forEach((it, i) => { const m = make('objects', it, i); if (sel.kind === 'objects' && sel.i === i) attach(m, false); });
}
function attach(m, showZ) {
  tc.attach(m);
  tc.showX = true; tc.showY = true; tc.showZ = showZ;
  tc.setTranslationSnap(snapOn ? 0.01 : null);
}

function buildDecor() {
  disposeGroup(decorGroup);
  // spawn regions
  spec.objects.forEach((o, i) => {
    const [cx, cy] = o.spawn.center, [ex, ey] = o.spawn.extent;
    const isSel = sel.kind === 'objects' && sel.i === i;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(1e-4, ex), Math.max(1e-4, ey)),
      new THREE.MeshBasicMaterial({ color: colorOf(o), transparent: true, opacity: isSel ? 0.28 : 0.14, side: THREE.DoubleSide, depthWrite: false }));
    plane.position.set(cx, cy, TOP + 0.0006);
    decorGroup.add(plane);
    const x0 = cx - ex / 2, x1 = cx + ex / 2, y0 = cy - ey / 2, y1 = cy + ey / 2, z = TOP + 0.0007;
    const pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => new THREE.Vector3(x, y, z));
    decorGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: colorOf(o) })));
  });
  // goals
  spec.goals.forEach((g, i) => {
    const o = spec.objects.find((x) => x.name === g.object);
    const t = spec.fixtures.find((x) => x.name === g.target);
    if (!o || !t) return;
    const a = new THREE.Vector3(o.spawn.center[0], o.spawn.center[1], TOP + halfHeight(o));
    const b = new THREE.Vector3(t.pos[0], t.pos[1], TOP + t.pos[2] + halfHeight(t));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
      new THREE.LineDashedMaterial({ color: sel.kind === 'goals' && sel.i === i ? 0xffd400 : 0xf59e0b, dashSize: 0.012, gapSize: 0.008 }));
    line.computeLineDistances();
    decorGroup.add(line);
  });
  // grippers. On a UR5 the right one is drawn on the flange instead.
  const h = spec.hands;
  const focus = new THREE.Vector3(spec.focus[0], spec.focus[1], TOP + spec.focus[2]);
  for (const [sgn, label] of [[1, 'left'], [-1, 'right']]) {
    const home = new THREE.Vector3(0, sgn * h.home_across, TOP + h.home_over_desk);
    const color = sgn > 0 ? 0x22c55e : 0x3b82f6;
    if (spec.embodiment === 'ur5' && label === 'right') {
      decorGroup.add(textSprite(label, 0.03, home.clone().add(new THREE.Vector3(0, 0, 0.04))));
      continue;
    }
    const parked = spec.embodiment === 'ur5';
    const at = parked ? new THREE.Vector3(0, sgn, TOP - 0.3) : home;
    const g = gripper(color);
    g.position.copy(at);
    const aim = parked ? [0, 0, -1] : focus.clone().sub(at).toArray();
    g.quaternion.copy(pointing(aim));
    decorGroup.add(g);
    decorGroup.add(textSprite(parked ? label + ' aside' : label, 0.03, at.clone().add(new THREE.Vector3(0, 0, 0.05))));
  }
  // focus
  const f = new THREE.Mesh(new THREE.OctahedronGeometry(0.008), new THREE.MeshBasicMaterial({ color: 0xef4444 }));
  f.position.set(spec.focus[0], spec.focus[1], TOP + spec.focus[2]);
  decorGroup.add(f);
}
function gripper(color) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.25 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.055, 0.032), mat);
  body.position.set(-0.02, 0, 0.004);
  g.add(body);
  for (const side of [-1, 1]) {
    const finger = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.008, 0.012), mat);
    finger.position.set(0.028, side * 0.016, -0.006);
    g.add(finger);
  }
  return g;
}
function pointing(dir) {
  const x = new THREE.Vector3(dir[0], dir[1], dir[2]);
  if (x.length() < 1e-8) x.set(1, 0, 0);
  x.normalize();
  let z = new THREE.Vector3(0, 0, 1).addScaledVector(x, -x.z);
  if (z.length() < 1e-6) z = new THREE.Vector3(1, 0, 0).addScaledVector(x, -x.x);
  z.normalize();
  const y = new THREE.Vector3().crossVectors(z, x).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}
function poseOf(obj, pose) {
  obj.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
  obj.quaternion.set(pose.quat[1], pose.quat[2], pose.quat[3], pose.quat[0]);
}
function ensureArmMeshes() {
  if (armGeo[ARM_LINKS[0][1]] || armLoading) return;
  armLoading = true;
  Promise.all(ARM_LINKS.map(([, file]) => stlLoader.loadAsync('/meshes/ur5/' + file).then((geo) => {
    geo.userData.shared = true;
    geo.computeVertexNormals();
    armGeo[file] = geo;
  }))).then(() => { armLoading = false; buildArms(); }).catch(() => { armLoading = false; });
}
function buildArms() {
  disposeGroup(armGroup);
  if (spec.embodiment !== 'ur5') return;
  ensureArmMeshes();
  const mat = new THREE.MeshStandardMaterial({ color: 0x737a84, roughness: 0.4, metalness: 0.45 });
  const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.75, 24), mat);
  ped.rotation.x = Math.PI / 2;
  ped.position.set(-0.48, -0.2, 0.375);
  armGroup.add(ped);
  if (!armPoses) return;
  for (const [name, file] of ARM_LINKS) {
    const pose = armPoses.links[name];
    if (!pose || !armGeo[file]) continue;
    const mesh = new THREE.Mesh(armGeo[file], mat);
    poseOf(mesh, pose);
    armGroup.add(mesh);
  }
  const tool = armPoses.links.tool0;
  if (tool) {
    const hand = gripper(0x3b82f6);
    poseOf(hand, tool);
    armGroup.add(hand);
  }
}
function refreshScene() { buildItems(); buildDecor(); buildArms(); }

function resize() {
  const w = vp.clientWidth, h = vp.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(vp);
(function loop() {
  requestAnimationFrame(loop);
  orbit.update();
  renderer.render(scene, camera);
})();

// click selection (ignore drags of the camera / gizmo)
const ray = new THREE.Raycaster();
let down = null;
renderer.domElement.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, axis: tc.axis }; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!down || e.button !== 0) return;
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
  const hadAxis = down.axis || tc.axis;
  down = null;
  if (moved > 4 || hadAxis || tc.dragging) return;
  const r = renderer.domElement.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObjects(itemGroup.children, true)[0];
  let obj = hit && hit.object;
  while (obj && obj.userData.kind == null) obj = obj.parent;
  if (obj && obj.userData.kind) select(obj.userData.kind, obj.userData.i);
  else select(null, -1);
});

// ---------------------------------------------------------------- derived: validate + generate (debounced)
let deriveTimer = null, deriveSeq = 0;
function scheduleDerive() {
  clearTimeout(deriveTimer);
  deriveTimer = setTimeout(derive, 350);
}
async function refreshArm(seq) {
  if (spec.embodiment !== 'ur5') { armPoses = null; buildArms(); return; }
  const h = spec.hands;
  const r = await api('/api/arm', {
    home: [0, -h.home_across, TOP + h.home_over_desk],
    focus: [spec.focus[0], spec.focus[1], TOP + spec.focus[2]],
  }, true);
  if (seq !== deriveSeq || !r || !r.links) return;
  armPoses = r;
  buildArms();
}
async function derive() {
  const seq = ++deriveSeq;
  refreshArm(seq);
  const body = serialize();
  const v = await api('/api/validate', body);
  if (seq !== deriveSeq) return;
  const errs = v && Array.isArray(v.errors) ? v.errors : [];
  renderErrors(errs, v === null);
  const g = await api('/api/generate', body);
  if (seq !== deriveSeq) return;
  const code = $('#pane-code code');
  if (!g) code.textContent = '# backend unavailable';
  else if (g.code) code.textContent = g.code;
  else code.textContent = '# no code generated yet\n# ' + (g.errors || []).map(errText).join('\n# ');
}
const errText = (e) => (typeof e === 'string' ? e : e && e.message ? e.message : JSON.stringify(e));
function renderErrors(errs, offline) {
  const pane = $('#pane-errors');
  pane.replaceChildren();
  const badge = $('#errBadge');
  badge.hidden = !errs.length;
  badge.textContent = errs.length;
  if (offline) pane.append(el('div', { class: 'err' }, 'Backend unreachable: validation unavailable.'));
  else if (!errs.length) pane.append(el('div', { class: 'ok' }, 'No errors.'));
  else pane.append(el('ul', { class: 'errlist err' }, errs.map((e) => el('li', {}, errText(e)))));
}

// ---------------------------------------------------------------- tabs
function showTab(name) {
  document.querySelectorAll('#tabs [data-tab]').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.pane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + name));
  $('#drawer').classList.remove('collapsed');
}
document.querySelectorAll('#tabs [data-tab]').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));
$('#drawerToggle').addEventListener('click', () => $('#drawer').classList.toggle('collapsed'));

// ---------------------------------------------------------------- check
let checking = false;
async function runCheck() {
  if (checking) return;
  checking = true;
  $('#btnCheck').disabled = true;
  showTab('check');
  const pane = $('#pane-check');
  pane.replaceChildren(el('div', {}, el('span', { class: 'spinner' }), 'Running check in the simulator (up to ~30 s)...'));
  const r = await api('/api/check', serialize());
  checking = false;
  $('#btnCheck').disabled = false;
  pane.replaceChildren();
  if (!r) { pane.append(el('div', { class: 'err' }, 'Check failed: no response from backend.')); return; }
  if (r.errors && r.errors.length) {
    pane.append(el('div', { class: 'err' }, 'Errors:'), el('ul', { class: 'errlist err' }, r.errors.map((e) => el('li', {}, errText(e)))));
  }
  if (r.ok !== undefined) {
    pane.append(el('div', { class: r.ok ? 'ok' : 'err' }, r.ok ? 'OK' : 'Not OK'));
    const kv = [['objects', r.objects], ['bodies', r.bodies], ['progress', r.progress], ['failed', r.failed]];
    for (const [k, v] of kv) if (v !== undefined) pane.append(el('div', {}, el('span', { class: 'muted' }, k + ': '), typeof v === 'object' ? JSON.stringify(v) : String(v)));
    if (r.log) pane.append(el('pre', { class: 'log' }, typeof r.log === 'string' ? r.log : JSON.stringify(r.log, null, 2)));
  }
  toast(r.ok ? 'Check passed' : 'Check finished: not OK', !r.ok);
}

// ---------------------------------------------------------------- toolbar actions
function setSpec(s, msg) {
  spec = normalize(s);
  sel = { kind: null, i: -1 };
  resetHistory();
  refreshAll();
  if (msg) toast(msg);
}
$('#btnNew').addEventListener('click', () => {
  if (hist.undo.length && !confirm('Discard the current spec and start a new one?')) return;
  setSpec(blankSpec(), 'New spec');
});
$('#btnImport').addEventListener('click', () => $('#fileIn').click());
$('#fileIn').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  try {
    const j = JSON.parse(await f.text());
    if (j.version !== 1) throw new Error('unsupported version ' + j.version);
    setSpec(j, `Imported ${f.name}`);
  } catch (err) { toast(`Import failed: ${err.message}`, true); }
});
$('#btnExport').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(serialize(), null, 2) + '\n'], { type: 'application/json' });
  const a = el('a', { href: URL.createObjectURL(blob), download: `${spec.module}.json` });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$('#btnSave').addEventListener('click', async () => {
  const r = await api('/api/save', serialize());
  if (!r) return;
  if (r.errors && r.errors.length) { renderErrors(r.errors, false); showTab('errors'); toast('Not saved: fix the errors', true); return; }
  const body = $('#dlgBody');
  body.replaceChildren(el('div', { class: 'h' }, 'Saved to repo'),
    el('div', { class: 'muted' }, `spec: ${r.spec_path}`), el('div', { class: 'muted' }, `module: ${r.module_path}`),
    el('div', { style: 'margin-top:8px' }, 'Task string:'), el('code', {}, r.task || ''));
  $('#dlgCopy').onclick = async () => {
    try { await navigator.clipboard.writeText(r.task || ''); toast('Copied'); } catch { toast('Copy failed: select the text manually', true); }
  };
  $('#dlg').showModal();
});
$('#dlgClose').addEventListener('click', () => $('#dlg').close());
$('#btnUndo').addEventListener('click', undo);
$('#btnRedo').addEventListener('click', redo);
$('#btnCheck').addEventListener('click', runCheck);
$('#snap').addEventListener('change', (e) => { snapOn = e.target.checked; tc.setTranslationSnap(snapOn ? 0.01 : null); });
$('#vTop').addEventListener('click', viewTop);
$('#vIso').addEventListener('click', viewIso);

async function loadSpecList() {
  const r = await api('/api/specs');
  const sel_ = $('#openSel');
  sel_.replaceChildren(el('option', { value: '' }, 'Open...'));
  if (r && Array.isArray(r.specs)) {
    for (const s of r.specs) sel_.append(el('option', { value: `${s.source}|${s.name}` }, `${s.source}/${s.name}`));
  }
}
$('#openSel').addEventListener('mousedown', loadSpecList);
$('#openSel').addEventListener('change', async (e) => {
  const [source, name] = e.target.value.split('|');
  e.target.value = '';
  if (!name) return;
  const r = await api(`/api/spec?source=${encodeURIComponent(source)}&name=${encodeURIComponent(name)}`);
  if (r && !r.errors) setSpec(r.spec || r, `Opened ${source}/${name}`);
  else if (r) toast(r.errors.map(errText).join('; '), true);
});

window.addEventListener('keydown', (e) => {
  const tag = (e.target.tagName || '').toLowerCase();
  const typing = tag === 'input' || tag === 'textarea' || tag === 'select';
  if ((e.ctrlKey || e.metaKey) && !typing) {
    const k = e.key.toLowerCase();
    if (k === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if (k === 'y') { e.preventDefault(); redo(); }
  } else if (!typing && (e.key === 'Delete' || e.key === 'Backspace') && sel.kind) {
    e.preventDefault(); remove(sel.kind, sel.i);
  }
});

// ---------------------------------------------------------------- init
(function init() {
  buildStatic();
  try {
    const d = localStorage.getItem(DRAFT_KEY);
    if (d) { spec = normalize(JSON.parse(d)); toast('Restored draft'); }
  } catch { spec = blankSpec(); }
  resetHistory();
  refreshAll();
  resize();
  loadSpecList();
})();
