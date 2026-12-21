const $ = (id) => document.getElementById(id);
const banner = $("banner");
let room = {
  show() {},
  select() {},
  setOffset() {},
  setYaw() {},
  play() { return false; },
  seek() {},
  replay() {},
  zoomBy() {},
  resetView() {},
  setLabels() {},
  listen() {},
};
let shown = null;
let plan = null;
let current = "";
let selected = { run: 0, stage: 0 };
let previewTimer = 0;
let schemas = {};
let film = null;
let experts = ["pickup", "sort"];
let past = [];
let future = [];
let savedText = "";
let playing = false;
let known = new Set();

const KNOBS = ["speed", "turn", "arrive", "arrive_yaw", "hold", "grip_time", "seconds"];
const HANDS = ["left", "right"];
const EXPERT_IDS = ["pickup", "sort_uncrossed", "sort_crossed"];

function stage(name = "above the brick") {
  return {
    name,
    kind: "object",
    color: "red",
    target: "brick",
    select: "nearest",
    x: 0,
    y: 0,
    z: 0.08,
    yaw: "match",
    yaw_offset: 0,
    opening: "open",
    freeze: true,
    frame: "target",
    clear_of: [],
  };
}

function made(name, body, select, z, opening) {
  const kind = body.kind === "geom" ? "anchor" : body.kind;
  return {
    ...stage(name),
    kind,
    color: body.color || null,
    target: body.name,
    select,
    z,
    opening,
  };
}

function blank() {
  return {
    task: "sort",
    fields: {},
    hand: "right",
    speed: 0.25,
    turn: 2.5,
    arrive: 0.008,
    arrive_yaw: 0.15,
    hold: 0.35,
    grip_time: 0.25,
    seconds: 45,
    motion: "ease",
    vary: {},
    runs: [{ name: "red", hand: "right", start: 0, repeat: false, stages: [stage()] }],
  };
}

function say(text, bad = false) {
  banner.hidden = text === "";
  banner.textContent = text;
  banner.style.background = bad ? "#3a1816" : "#24301c";
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

async function refresh(select) {
  const { plans } = await api("/api/plans");
  known = new Set(plans.map((item) => item.name));
  const list = $("plans");
  list.replaceChildren();
  for (const item of plans) {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = item.name === current ? "on" : "";
    const title = document.createElement("strong");
    title.textContent = item.name;
    const meta = document.createElement("span");
    meta.textContent = item.task;
    button.append(title, meta);
    button.addEventListener("click", () => {
      if (!leave()) return;
      open(item.name).catch((error) => say(error.message, true));
    });
    li.append(button);
    list.append(li);
  }
  if (select) await open(select);
}

function normalize(raw) {
  if (!raw.motion) raw.motion = "linear";
  if (!raw.vary) raw.vary = {};
  for (const run of raw.runs) {
    if (!run.hand) run.hand = raw.hand;
    if (run.start === undefined) run.start = null;
    for (const item of run.stages) {
      if (!item.frame) item.frame = "target";
      if (!item.expert) delete item.expert;
    }
  }
  return raw;
}

function dirty() {
  return plan !== null && JSON.stringify(plan) !== savedText;
}

function markDirty() {
  const changed = dirty();
  $("save").textContent = changed ? "Save •" : "Save";
  $("save").classList.toggle("dirty", changed);
  const name = current || "Pathing";
  document.title = changed ? `• ${name} · Pathing` : current ? `${name} · Pathing` : "Pathing";
}

function remember() {
  if (!plan) return;
  const text = JSON.stringify(plan);
  if (past.at(-1) !== text) {
    past.push(text);
    if (past.length > 200) past.shift();
    future = [];
  }
  markDirty();
}

async function settle() {
  await fill();
  try {
    readSettings();
  } catch {
    // a vary line that does not parse stays as typed until it is fixed
  }
  savedText = JSON.stringify(plan);
  past = [savedText];
  future = [];
  markDirty();
}

async function restore(text) {
  plan = JSON.parse(text);
  const run = plan.runs[selected.run];
  if (!run) selected = { run: 0, stage: 0 };
  else if (!run.stages[selected.stage]) selected.stage = Math.max(0, run.stages.length - 1);
  await fill();
  markDirty();
  schedulePreview();
}

function undo() {
  if (past.length < 2) return say("nothing to undo");
  future.push(past.pop());
  restore(past.at(-1)).then(() => say("undone")).catch((error) => say(error.message, true));
}

function redo() {
  if (!future.length) return say("nothing to redo");
  const text = future.pop();
  past.push(text);
  restore(text).then(() => say("redone")).catch((error) => say(error.message, true));
}

function leave() {
  return !dirty() || window.confirm(`Discard the unsaved changes to ${current}?`);
}

async function open(name) {
  const body = await api(`/api/plan?name=${encodeURIComponent(name)}`);
  current = body.name;
  plan = normalize(body.plan);
  selected = { run: 0, stage: 0 };
  $("editor").hidden = false;
  await settle();
  await refresh();
  schedulePreview();
}

async function fill() {
  $("name").value = current;
  $("task").value = plan.task;
  $("hand").value = plan.hand;
  $("motion").value = plan.motion || "linear";
  $("vary").value = Object.entries(plan.vary || {}).map(([name, amount]) => `${name} ${amount}`).join("\n");
  for (const key of KNOBS) $(key).value = plan[key];
  await renderFields();
  renderRuns();
  syncYaw();
}

function readSettings() {
  plan.task = $("task").value;
  plan.hand = $("hand").value;
  plan.motion = $("motion").value;
  plan.vary = readVary($("vary").value);
  for (const key of KNOBS) plan[key] = Number($(key).value);
  const spec = schemas[plan.task];
  if (spec) plan.fields = collectFields(spec);
}

function castField(field, value) {
  if (field.kind === "bool") return value === "true";
  if (field.kind === "int") return Number.parseInt(value, 10);
  if (field.kind === "float") return Number(value);
  return value;
}

function collectFields(spec) {
  const next = {};
  const pinned = [];
  for (const field of spec.fields) {
    const node = document.querySelector(`[data-field="${field.name}"]`);
    if (!node || node.value === "") continue;
    next[field.name] = castField(field, node.value);
    pinned.push(field.name);
  }
  if (spec.pins && pinned.length) next.pinned = pinned;
  return next;
}

async function renderFields() {
  const root = $("task-fields");
  if (!root) return;
  if (!schemas[plan.task]) schemas[plan.task] = await api(`/api/schema?task=${encodeURIComponent(plan.task)}`);
  const spec = schemas[plan.task];
  const fields = plan.fields || {};
  const pinned = new Set(fields.pinned || Object.keys(fields).filter((key) => key !== "pinned"));
  root.replaceChildren();
  for (const field of spec.fields) {
    const label = document.createElement("label");
    label.textContent = field.seeded ? `${field.name}  (blank = this seed)` : field.name;
    let control;
    if (field.kind === "bool" || field.kind === "choice") {
      control = document.createElement("select");
      const blank = document.createElement("option");
      blank.value = "";
      blank.textContent = field.seeded ? "this seed" : "default";
      control.append(blank);
      const options = field.kind === "bool" ? ["true", "false"] : field.choices;
      for (const option of options) {
        const node = document.createElement("option");
        node.value = option;
        node.textContent = option;
        control.append(node);
      }
    } else {
      control = document.createElement("input");
      if (field.kind === "int" || field.kind === "float") {
        control.type = "number";
        control.step = field.kind === "int" ? "1" : "0.01";
      }
      control.placeholder = field.seeded ? "this seed" : "";
    }
    const held = field.seeded ? pinned.has(field.name) : fields[field.name] !== undefined;
    if (held && fields[field.name] !== undefined) control.value = String(fields[field.name]);
    control.dataset.field = field.name;
    control.addEventListener("change", () => {
      readSettings();
      schedulePreview();
    });
    label.append(control);
    root.append(label);
  }
}

function currentStage() {
  return plan?.runs[selected.run]?.stages[selected.stage] ?? null;
}

function handOrder(hand) {
  const rows = plan.runs.map((run, index) => ({ run, index })).filter((item) => item.run.hand === hand);
  const timed = rows.filter((item) => item.run.start != null && item.run.start !== "");
  timed.sort((a, b) => Number(a.run.start) - Number(b.run.start) || a.index - b.index);
  const floating = rows.filter((item) => item.run.start == null || item.run.start === "");
  return [...timed, ...floating].map((item) => item.index);
}

function expertsInEffect() {
  const effect = new Map();
  for (const hand of HANDS) {
    let phase = "pickup";
    for (const runIndex of handOrder(hand)) {
      plan.runs[runIndex].stages.forEach((item, stageIndex) => {
        if (item.expert) phase = item.expert;
        effect.set(`${runIndex}:${stageIndex}`, { phase, named: Boolean(item.expert) });
      });
    }
  }
  return effect;
}

function renderExpertStatus(effect) {
  const node = $("expert-status");
  if (!node || !plan) return;
  node.classList.remove("warn");
  const named = plan.runs.flatMap((run) => run.stages).filter((item) => item.expert).length;
  if (!named) {
    node.textContent = "expert_id is not recorded. Set expert on a stage (pickup at the reach, sort once the hand holds its brick) to record it with every kept episode.";
    return;
  }
  const problems = [];
  const hands = new Set(plan.runs.map((run) => run.hand));
  for (const hand of HANDS) if (!hands.has(hand)) problems.push(`it needs a ${hand} run, since expert_id is for two-handed plans`);
  const bodies = new Set((shown?.bodies || []).map((body) => body.name));
  if (shown && !(bodies.has("red_bin") && bodies.has("blue_bin"))) {
    problems.push("the room needs a red_bin and a blue_bin to tell crossed from uncrossed");
  }
  for (const hand of HANDS) {
    if (!hands.has(hand)) continue;
    const sorts = handOrder(hand).some((runIndex) =>
      plan.runs[runIndex].stages.some((_, stageIndex) => effect.get(`${runIndex}:${stageIndex}`)?.phase === "sort"),
    );
    if (!sorts) problems.push(`the ${hand} hand never reaches sort, so expert_id stays 0`);
  }
  if (problems.length) {
    node.classList.add("warn");
    node.textContent = `expert_id: ${problems.join("; ")}.`;
    return;
  }
  const stages = named === 1 ? "1 stage names" : `${named} stages name`;
  node.textContent = `expert_id is recorded (int64, one per row, meta["expert_id"]): 0 pickup until both hands reach sort, then 1 if each brick goes to the bin on its own side, 2 if they cross (pile plans: 1 to the left bin, 2 to the right bin). ${stages} an expert.`;
}

function paintExperts() {
  if (!plan) return;
  const effect = expertsInEffect();
  for (const node of document.querySelectorAll("[data-expert-badge]")) {
    const state = effect.get(node.dataset.expertBadge);
    if (!state) continue;
    node.className = `badge ${state.phase}${state.named ? " set" : ""}`;
    node.textContent = state.named ? `expert ${state.phase}` : `${state.phase}, inherited`;
    node.title = state.named ? "This stage sets the expert" : "The expert an earlier stage of this hand set";
  }
  for (const node of document.querySelectorAll("[data-run-experts]")) {
    const runIndex = Number(node.dataset.runExperts);
    const phases = [];
    plan.runs[runIndex].stages.forEach((_, stageIndex) => {
      const phase = effect.get(`${runIndex}:${stageIndex}`)?.phase;
      if (phase && phases.at(-1) !== phase) phases.push(phase);
    });
    node.textContent = phases.join(" → ") || "no stages";
  }
  renderExpertStatus(effect);
}

function expertText(id) {
  return id == null ? "" : `expert_id ${id} · ${EXPERT_IDS[id] ?? "?"}`;
}

function expertRuns(payload) {
  const labels = payload?.experts;
  if (!labels?.length) return "";
  const parts = [];
  labels.forEach((id, index) => {
    if (index === 0 || id !== labels[index - 1]) parts.push(`${EXPERT_IDS[id] ?? id} (${id}) from ${seconds(payload.times[index])}`);
  });
  return `expert_id  ${parts.join("  →  ")}`;
}

function selectStage(run, stage, fromRoom = false) {
  selected = { run, stage };
  for (const card of document.querySelectorAll(".stage")) {
    const on = Number(card.dataset.run) === run && Number(card.dataset.stage) === stage;
    card.classList.toggle("selected", on);
    if (on) card.scrollIntoView({ block: "nearest" });
  }
  syncYaw();
  if (!fromRoom) room.select(run, stage);
  const item = currentStage();
  if (!item) return;
  const marker = shown?.markers?.find((row) => row.run === run && row.stage === stage);
  const who = marker?.lock ? `   ${marker.lock}` : marker?.missing ? "   nothing matches" : "";
  $("view-status").textContent = `${item.name}${who}   ${placedText(item, marker)}`;
}

function readOffset(value) {
  const text = String(value ?? "").trim().replace(/\s+/g, "");
  const named = text.match(/^([-+0-9.eE]+)?\(\^([A-Za-z_][\w]*)\)$/);
  if (named) return { center: named[1] === undefined ? 0 : Number(named[1]), half: 0, name: named[2] };
  const inline = text.match(/^([-+0-9.eE]+)?(?:\^|\(\^)([-+0-9.eE]+)\)?$/);
  if (inline && text.includes("^")) {
    return { center: inline[1] === undefined ? 0 : Number(inline[1]), half: Number(inline[2]), name: "" };
  }
  const center = Number(text);
  return { center: Number.isNaN(center) ? 0 : center, half: 0, name: "" };
}

function formatOffset(center, current) {
  const parsed = readOffset(current);
  const shown = Math.round(center * 10000) / 10000;
  if (parsed.name) return shown === 0 ? `(^${parsed.name})` : `${shown}(^${parsed.name})`;
  if (parsed.half) return shown === 0 ? `(^${parsed.half})` : `${shown}(^${parsed.half})`;
  return shown;
}

function placedText(item, marker) {
  if (!marker?.varied || !marker.drawn) return `x ${item.x}  y ${item.y}  z ${item.z}`;
  const [x, y, z, yaw] = marker.drawn;
  return `x ${item.x} → ${x}   y ${item.y} → ${y}   z ${item.z} → ${z}   yaw ${item.yaw_offset} → ${yaw}°`;
}

function readVary(text) {
  const vary = {};
  for (const line of text.split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts.length === 1 && parts[0] === "") continue;
    if (parts.length !== 2 || Number.isNaN(Number(parts[1])) || !/^[A-Za-z_][\w]*$/.test(parts[0])) {
      throw new Error(`vary wants "name amount", not ${line}`);
    }
    vary[parts[0]] = Number(parts[1]);
  }
  return vary;
}

function syncYaw() {
  const item = currentStage();
  const offset = item ? readOffset(item.yaw_offset).center : 0;
  $("view-yaw").value = String(offset);
  $("view-yaw-read").textContent = String(offset);
}

function writeOffset(run, stage, offset) {
  const item = plan.runs[run].stages[stage];
  item.x = formatOffset(offset.x, item.x);
  item.y = formatOffset(offset.y, item.y);
  item.z = formatOffset(offset.z, item.z);
  for (const key of ["x", "y", "z"]) {
    const node = document.querySelector(
      `[data-run="${run}"][data-stage="${stage}"][data-key="${key}"]`,
    );
    if (node && document.activeElement !== node) node.value = String(item[key]);
  }
  $("view-status").textContent = `${item.name}   x ${offset.x}  y ${offset.y}  z ${offset.z}`;
}

function seconds(value) {
  const text = (Math.round(Number(value) * 100) / 100).toFixed(2).replace(/0$/, "").replace(/\.0$/, "");
  return `${text}s`;
}

function spanSeconds() {
  const starts = plan.runs
    .map((run) => run.start)
    .filter((value) => value != null && value !== "")
    .map(Number)
    .filter((value) => !Number.isNaN(value));
  const ends = (shown?.schedule || []).map((row) => Number(row.end)).filter((value) => !Number.isNaN(value));
  const marks = [...starts, ...ends];
  const latest = marks.length ? Math.max(...marks) : 0;
  const floats = plan.runs.filter((run) => run.start == null || run.start === "").length;
  return Math.max(8, latest + 2, floats * 1.5 + 2);
}

function renderTimeline() {
  const root = $("timeline");
  if (!root || !plan) return;
  const span = spanSeconds();
  root.replaceChildren();
  const note = document.createElement("p");
  note.className = "hint";
  note.textContent = "Drag a run to when it starts. The bar is how long its stages take, and the time at the right is when they finish.";
  const ruler = document.createElement("div");
  ruler.className = "ruler";
  const step = span > 16 ? 2 : 1;
  for (let second = 0; second <= span; second += step) {
    const tick = document.createElement("span");
    tick.className = "tick";
    tick.style.left = `${(second / span) * 100}%`;
    tick.textContent = `${second}`;
    ruler.append(tick);
  }
  root.append(note, ruler);
  for (const hand of ["right", "left"]) {
    const lane = document.createElement("div");
    lane.className = "lane";
    const label = document.createElement("span");
    label.textContent = hand;
    const track = document.createElement("div");
    track.className = "lane-track";
    lane.append(label, track);
    root.append(lane);
    for (const placed of laneLayout(hand, span)) {
      if (placed.end != null && placed.end > placed.at) {
        const bar = document.createElement("div");
        bar.className = `span ${hand}`;
        bar.style.left = `${(placed.at / span) * 100}%`;
        bar.style.width = `${((placed.end - placed.at) / span) * 100}%`;
        const mark = document.createElement("span");
        mark.className = "end";
        mark.style.left = `${(placed.end / span) * 100}%`;
        mark.textContent = seconds(placed.end);
        track.append(bar, mark);
      }
      const flag = document.createElement("button");
      flag.type = "button";
      flag.className = `flag ${hand}`;
      flag.style.left = `${(placed.at / span) * 100}%`;
      flag.textContent = placed.floating ? `${placed.run.name} · after` : `${placed.run.name} · ${seconds(placed.at)}`;
      flag.addEventListener("pointerdown", (event) => dragStart(event, placed.index, track, span, flag));
      track.append(flag);
    }
  }
}

function laneLayout(hand, span) {
  const rows = plan.runs.map((run, index) => ({ run, index })).filter((item) => item.run.hand === hand);
  const timed = rows.filter((item) => item.run.start != null && item.run.start !== "");
  timed.sort((a, b) => Number(a.run.start) - Number(b.run.start));
  const floating = rows.filter((item) => item.run.start == null || item.run.start === "");
  const placed = timed.map((item) => ({ ...item, at: Number(item.run.start), floating: false, end: null }));
  let cursor = placed.length ? Math.max(...placed.map((item) => item.at)) : -1.5;
  if (!placed.length) cursor = -1.5;
  const times = new Map((shown?.schedule || []).map((row) => [row.run, row]));
  for (const item of floating) {
    const timing = times.get(item.index);
    const at = timing ? Number(timing.start) : Math.min(span - 0.4, cursor + 1.5);
    cursor = at;
    placed.push({ ...item, at: Math.max(0, at), floating: true, end: null });
  }
  for (const item of placed) {
    const timing = times.get(item.index);
    if (!timing) continue;
    item.end = Number(timing.end);
    if (item.floating) item.at = Number(timing.start);
  }
  return placed;
}

function dragStart(event, index, track, span, flag) {
  event.preventDefault();
  event.stopPropagation();
  const run = plan.runs[index];
  const originX = event.clientX;
  const origin = run.start == null || run.start === "" ? parseFloat(flag.style.left) / 100 * span : Number(run.start);
  const moved = { value: false };
  flag.setPointerCapture(event.pointerId);
  function move(ev) {
    const width = track.clientWidth || 1;
    const next = origin + ((ev.clientX - originX) / width) * span;
    const snapped = Math.max(0, Math.round(next * 20) / 20);
    if (Math.abs(snapped - origin) <= 0.02) return;
    moved.value = true;
    run.start = snapped;
    flag.style.left = `${(snapped / span) * 100}%`;
    flag.textContent = `${run.name} · ${seconds(snapped)}`;
    const field = document.querySelector(`[data-run-start="${index}"]`);
    if (field) field.value = String(snapped);
  }
  function up(ev) {
    move(ev);
    flag.removeEventListener("pointermove", move);
    flag.removeEventListener("pointerup", up);
    if (!moved.value) selectStage(index, 0);
    renderTimeline();
    if (moved.value) schedulePreview();
  }
  flag.addEventListener("pointermove", move);
  flag.addEventListener("pointerup", up);
}

function renderRuns() {
  const root = $("runs");
  root.replaceChildren();
  for (const run of plan.runs) if (!run.hand) run.hand = plan.hand;
  renderTimeline();
  plan.runs.forEach((run, runIndex) => {
    const card = document.createElement("section");
    card.className = "run";
    const title = document.createElement("h2");
    const name = input(run.name, (value) => {
      run.name = value;
      renderTimeline();
    });
    const hand = document.createElement("select");
    for (const option of ["right", "left"]) {
      const node = document.createElement("option");
      node.value = option;
      node.textContent = option;
      hand.append(node);
    }
    hand.value = run.hand;
    hand.addEventListener("change", () => {
      run.hand = hand.value;
      renderTimeline();
      schedulePreview();
    });
    const startLabel = document.createElement("label");
    startLabel.textContent = "start s";
    const start = document.createElement("input");
    start.type = "number";
    start.min = "0";
    start.step = "0.1";
    start.placeholder = "after";
    start.dataset.runStart = String(runIndex);
    start.value = run.start == null ? "" : String(run.start);
    start.addEventListener("input", () => {
      run.start = start.value === "" ? null : Number(start.value);
      renderTimeline();
      paintExperts();
    });
    startLabel.append(start);
    const repeat = document.createElement("label");
    repeat.className = "check";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = run.repeat;
    box.addEventListener("change", () => { run.repeat = box.checked; });
    repeat.append(box, document.createTextNode("repeat"));
    const remove = button("Remove run", () => {
      const many = run.stages.length > 1;
      if (many && !window.confirm(`Remove the run ${run.name} and its ${run.stages.length} stages?`)) return;
      plan.runs.splice(runIndex, 1);
      if (selected.run >= plan.runs.length) selected = { run: 0, stage: 0 };
      renderRuns();
      schedulePreview();
    });
    const phases = document.createElement("span");
    phases.className = "badge";
    phases.title = "The experts this run's stages are in";
    phases.dataset.runExperts = String(runIndex);
    title.append(name, hand, startLabel, repeat, phases, remove);
    card.append(title);
    run.stages.forEach((item, stageIndex) => card.append(stageCard(run, runIndex, item, stageIndex)));
    const add = button("Add stage", () => {
      const previous = run.stages.at(-1);
      const next = previous ? structuredClone(previous) : stage();
      next.name = "next";
      delete next.expert;
      run.stages.push(next);
      selected = { run: runIndex, stage: run.stages.length - 1 };
      renderRuns();
      schedulePreview();
    });
    card.append(add);
    root.append(card);
  });
  selectStage(selected.run, selected.stage);
  paintExperts();
}

function stageCard(run, runIndex, item, stageIndex) {
  const card = document.createElement("div");
  card.className = "stage";
  card.dataset.run = String(runIndex);
  card.dataset.stage = String(stageIndex);
  card.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    selectStage(runIndex, stageIndex);
  });
  const head = document.createElement("div");
  head.className = "card-head";
  const number = document.createElement("span");
  number.className = "stage-no";
  number.textContent = `#${stageIndex + 1}`;
  const lock = document.createElement("p");
  lock.className = "lock";
  lock.textContent = "resolving…";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.dataset.expertBadge = `${runIndex}:${stageIndex}`;
  head.append(number, lock, badge);
  card.append(head);
  const fields = [
    ["name", "text"],
    ["kind", ["object", "anchor"]],
    ["color", ["", "red", "blue", "same"]],
    ["target", "text"],
    ["select", ["nearest", "first", "same", "top"]],
    ["x", "offset"],
    ["y", "offset"],
    ["z", "offset"],
    ["yaw", ["match", "fixed"]],
    ["yaw_offset", "offset"],
    ["frame", ["target", "absolute", "home"]],
  ];
  for (const [key, kind] of fields) {
    const label = document.createElement("label");
    const named = key === "yaw_offset" ? "yaw offset °" : key;
    const world = item.frame === "absolute" && (key === "x" || key === "y" || key === "z");
    label.append(document.createTextNode(world ? `${key} world` : named));
    let control;
    if (Array.isArray(kind)) {
      control = document.createElement("select");
      for (const option of kind) {
        const node = document.createElement("option");
        node.value = option;
        node.textContent = option === "" ? "any" : option;
        control.append(node);
      }
      control.value = item[key] ?? "";
      control.addEventListener("change", () => {
        item[key] = key === "color" && control.value === "" ? null : control.value;
        if (key === "yaw") room.setYaw(runIndex, stageIndex, readOffset(item.yaw_offset).center, item.yaw);
        if (key === "frame") {
          renderRuns();
          schedulePreview();
        }
        if (["kind", "color", "target", "select"].includes(key)) schedulePreview();
      });
    } else if (kind === "offset") {
      control = document.createElement("input");
      control.value = item[key];
      control.placeholder = "(^0.01) or 0.02(^slip)";
      control.addEventListener("change", () => {
        const parsed = readOffset(control.value);
        item[key] = parsed.half || parsed.name ? control.value.trim().replace(/\s+/g, "") : parsed.center;
        control.value = item[key];
        if (key === "x" || key === "y" || key === "z") {
          room.setOffset(
            runIndex,
            stageIndex,
            readOffset(item.x).center,
            readOffset(item.y).center,
            readOffset(item.z).center,
          );
        }
        if (key === "yaw_offset") {
          syncYaw();
          room.setYaw(runIndex, stageIndex, readOffset(item.yaw_offset).center, item.yaw);
        }
        schedulePreview();
      });
    } else if (kind === "number") {
      control = document.createElement("input");
      control.type = "number";
      control.step = key === "yaw_offset" ? "1" : "0.001";
      control.value = item[key];
      control.addEventListener("input", () => {
        item[key] = Number(control.value);
        if (key === "x" || key === "y" || key === "z") {
          room.setOffset(runIndex, stageIndex, item.x, item.y, item.z);
        }
        if (key === "yaw_offset") {
          syncYaw();
          room.setYaw(runIndex, stageIndex, item.yaw_offset, item.yaw);
        }
      });
    } else {
      control = document.createElement("input");
      control.value = item[key] ?? "";
      control.addEventListener("input", () => { item[key] = control.value; });
      if (key === "target") control.addEventListener("change", () => schedulePreview());
    }
    control.dataset.run = String(runIndex);
    control.dataset.stage = String(stageIndex);
    control.dataset.key = key;
    label.append(control);
    card.append(label);
  }
  const opening = document.createElement("label");
  opening.textContent = "opening";
  const jaw = document.createElement("input");
  jaw.value = item.opening ?? "open";
  jaw.placeholder = "open, shut, or radians";
  jaw.dataset.run = String(runIndex);
  jaw.dataset.stage = String(stageIndex);
  jaw.dataset.key = "opening";
  jaw.addEventListener("change", () => {
    const text = jaw.value.trim();
    item.opening = text === "open" || text === "shut" || text === "" ? (text || "open") : Number(text);
    schedulePreview();
  });
  opening.append(jaw);
  card.append(opening);
  const seatLabel = document.createElement("label");
  seatLabel.textContent = "seat";
  seatLabel.title = "Meters the fingertips sit above the locked body's top face (which face is up), replacing z. Blank uses z.";
  const seat = document.createElement("input");
  seat.value = item.seat ?? "";
  seat.placeholder = "meters over the top face";
  seat.dataset.run = String(runIndex);
  seat.dataset.stage = String(stageIndex);
  seat.dataset.key = "seat";
  seat.addEventListener("change", () => {
    const text = seat.value.trim();
    if (text === "") delete item.seat;
    else item.seat = Number(text);
    schedulePreview();
  });
  seatLabel.append(seat);
  card.append(seatLabel);
  const expertLabel = document.createElement("label");
  expertLabel.textContent = "expert (expert_id)";
  expertLabel.title = "The phase this hand is in from this stage on. Blank keeps the one an earlier stage set; a hand starts in pickup.";
  const expert = document.createElement("select");
  for (const option of ["", ...experts]) {
    const node = document.createElement("option");
    node.value = option;
    node.textContent = option === "" ? "inherit" : option;
    expert.append(node);
  }
  expert.value = item.expert ?? "";
  expert.dataset.run = String(runIndex);
  expert.dataset.stage = String(stageIndex);
  expert.dataset.key = "expert";
  expert.addEventListener("change", () => {
    if (expert.value === "") delete item.expert;
    else item.expert = expert.value;
    paintExperts();
    schedulePreview();
  });
  expertLabel.append(expert);
  card.append(expertLabel);
  const freeze = document.createElement("label");
  freeze.className = "check";
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = item.freeze !== false;
  box.addEventListener("change", () => { item.freeze = box.checked; });
  freeze.append(box, document.createTextNode("freeze"));
  const clear = document.createElement("label");
  clear.className = "wide";
  clear.append(
    document.createTextNode("skip picks near a body  (name, then radius in meters, one a line)"),
  );
  const area = document.createElement("textarea");
  area.rows = 2;
  area.value = (item.clear_of || []).map((entry) => `${entry.name} ${entry.radius}`).join("\n");
  area.addEventListener("change", () => {
    try {
      item.clear_of = parseClear(area.value);
      say("");
      schedulePreview();
    } catch (error) {
      say(error.message, true);
    }
  });
  clear.append(area);
  const controls = document.createElement("div");
  controls.className = "row";
  controls.append(
    button("Up", () => move(run.stages, stageIndex, -1)),
    button("Down", () => move(run.stages, stageIndex, 1)),
    button("Duplicate", () => {
      run.stages.splice(stageIndex + 1, 0, structuredClone(item));
      selected = { run: runIndex, stage: stageIndex + 1 };
      renderRuns();
      schedulePreview();
    }),
    button("Remove", () => {
      run.stages.splice(stageIndex, 1);
      if (selected.stage >= run.stages.length) selected.stage = Math.max(0, run.stages.length - 1);
      renderRuns();
      schedulePreview();
    }),
  );
  card.append(freeze, clear, controls);
  return card;
}

function parseClear(text) {
  const rows = [];
  for (const line of text.split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts.length === 1 && parts[0] === "") continue;
    if (parts.length !== 2 || Number.isNaN(Number(parts[1]))) {
      throw new Error(`clear of wants "name radius", not ${line}`);
    }
    rows.push({ name: parts[0], radius: Number(parts[1]) });
  }
  return rows;
}

function move(list, index, step) {
  const next = index + step;
  if (next < 0 || next >= list.length) return;
  const [item] = list.splice(index, 1);
  list.splice(next, 0, item);
  if (selected.stage === index) selected.stage = next;
  renderRuns();
  schedulePreview();
}

function input(value, onInput) {
  const node = document.createElement("input");
  node.value = value;
  node.addEventListener("input", () => onInput(node.value));
  return node;
}

function button(text, onClick) {
  const node = document.createElement("button");
  node.type = "button";
  node.textContent = text;
  node.addEventListener("click", () => {
    try {
      onClick();
      say("");
    } catch (error) {
      say(error.message, true);
    }
  });
  return node;
}

function assign(body) {
  const item = currentStage();
  if (!item) return;
  item.kind = body.kind === "geom" ? "anchor" : body.kind;
  item.color = body.color || null;
  item.target = body.name;
  if (item.select === "same") item.select = "nearest";
  renderRuns();
  schedulePreview();
  say(`target ${body.name}`);
}

function openStart(hand) {
  const same = plan.runs.filter((run) => run.hand === hand);
  const times = same
    .map((run) => run.start)
    .filter((value) => value != null && value !== "")
    .map(Number);
  if (times.length) return Math.round((Math.max(...times) + 2) * 10) / 10;
  return same.length ? 2 : 0;
}

function suggestRun() {
  const other = plan.hand === "right" ? "left" : "right";
  const taken = plan.runs.some(
    (run) => run.hand === other && run.start != null && Number(run.start) === 0,
  );
  if (plan.runs.length && !taken) return { hand: other, start: 0 };
  return { hand: plan.hand, start: openStart(plan.hand) };
}

function addGrasp(body) {
  const label = body.name;
  const placed = suggestRun();
  plan.runs.push({
    name: label,
    hand: placed.hand,
    start: placed.start,
    repeat: false,
    stages: [
      made(`above ${label}`, body, "nearest", 0.12, "open"),
      made(`down onto ${label}`, body, "same", 0.0, "open"),
      made("close", body, "same", 0.0, "shut"),
      made("lift", body, "same", 0.12, "shut"),
    ],
  });
  selected = { run: plan.runs.length - 1, stage: 0 };
  renderRuns();
  schedulePreview();
}

function addRelease(body) {
  const run = plan.runs[selected.run] ?? plan.runs.at(-1);
  if (!run) return;
  const label = body.name;
  const stages = [
    made(`above ${label}`, body, "nearest", 0.12, "shut"),
    made(`down to ${label}`, body, "same", 0.02, "shut"),
    made("open", body, "same", 0.02, "open"),
    made("back off", body, "same", 0.12, "open"),
  ];
  const at = run.stages.length;
  run.stages.push(...stages);
  selected = { run: plan.runs.indexOf(run), stage: at };
  renderRuns();
  schedulePreview();
}

function renderBodies(bodies) {
  const root = $("bodies");
  root.replaceChildren();
  for (const body of bodies) {
    const row = document.createElement("div");
    row.className = "body-row";
    const color = body.color ? ` (${body.color})` : "";
    const name = button(`${body.kind}  ${body.name}${color}`, () => assign(body));
    row.append(name, button("Grasp", () => addGrasp(body)), button("Release", () => addRelease(body)));
    root.append(row);
  }
}

function paintLocks() {
  if (!shown) return;
  for (const marker of shown.markers) {
    const card = document.querySelector(
      `.stage[data-run="${marker.run}"][data-stage="${marker.stage}"] .lock`,
    );
    if (!card) continue;
    card.textContent = marker.missing ? "nothing matches" : `aims at ${marker.lock}`;
  }
}

function noteRealized(realized) {
  if (!realized) return;
  for (const [key, value] of Object.entries(realized)) {
    const node = document.querySelector(`[data-field="${key}"]`);
    if (node && node.value === "") node.placeholder = String(value);
  }
}

function showFilm(payload) {
  film = payload;
  const scrub = $("scrub");
  scrub.disabled = false;
  scrub.max = String(Math.max(0, payload.times.length - 1));
  scrub.value = "0";
  $("replay").disabled = false;
  const labels = payload.experts;
  $("expert-now").textContent = labels ? "" : "no expert_id: no stage names an expert";
  const started = room.play(payload, (frame) => {
    $("caption").textContent = frame.caption;
    if (frame.score) $("score").textContent = frame.score;
    if (labels) $("expert-now").textContent = expertText(labels[frame.index]);
    if (document.activeElement !== scrub) scrub.value = String(frame.index);
  });
  if (!started) say("the room and the playback do not match; refresh the room and play again", true);
}

function schedulePreview() {
  remember();
  paintExperts();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(() => loadPreview().catch((error) => say(error.message, true)), 200);
}

async function loadPreview() {
  if (!plan) return;
  readSettings();
  $("view-status").textContent = "reading the room…";
  const body = await api("/api/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      task: plan.task,
      fields: plan.fields,
      seed: Number($("seed").value),
      hand: plan.hand,
      plan,
    }),
  });
  shown = body;
  room.show(body);
  room.select(selected.run, selected.stage);
  paintLocks();
  if (body.score) $("score").textContent = body.score;
  noteRealized(body.realized);
  renderBodies(body.bodies);
  renderTimeline();
  paintExperts();
  const marker = body.markers.find((item) => item.run === selected.run && item.stage === selected.stage);
  if (marker?.missing) $("view-status").textContent = "that stage matches nothing in this seed";
  else if (marker) {
    const item = plan.runs[marker.run].stages[marker.stage];
    $("view-status").textContent = `${marker.name}   ${placedText(item, marker)}`;
  } else $("view-status").textContent = `finger reach ${body.reach} m`;
}

async function save() {
  document.activeElement?.blur?.();
  readSettings();
  const name = $("name").value.trim();
  if (name !== current && known.has(name) && !window.confirm(`A plan named ${name} exists. Replace it?`)) {
    say("not saved");
    return false;
  }
  const body = await api("/api/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, plan }),
  });
  current = body.name;
  plan = normalize(body.plan);
  await fill();
  try {
    readSettings();
  } catch {
    // the saved plan parsed, so its settings read back
  }
  savedText = JSON.stringify(plan);
  remember();
  await refresh();
  say(`saved ${current}`);
  return true;
}

import("/view.js")
  .then(({ mount }) => {
    room = mount($("view"));
    room.listen({
      select(run, stage) { selectStage(run, stage, true); },
      move(run, stage, offset) { writeOffset(run, stage, offset); },
      drop() { schedulePreview(); },
    });
    room.setLabels($("labels").checked);
    if (shown) {
      room.show(shown);
      room.select(selected.run, selected.stage);
    }
  })
  .catch((error) => say(`3D view did not load: ${error.message}`, true));

$("new").addEventListener("click", async () => {
  if (!leave()) return;
  current = "new-plan";
  plan = blank();
  selected = { run: 0, stage: 0 };
  $("editor").hidden = false;
  await settle();
  savedText = "";
  markDirty();
  schedulePreview();
  say("not saved yet");
});

$("save").addEventListener("click", () => save().catch((error) => say(error.message, true)));

$("delete").addEventListener("click", async () => {
  if (current === "" || !known.has(current)) return say("this plan is not saved, so there is nothing to delete");
  if (!window.confirm(`Delete pathing/plans/${current}.json? This cannot be undone.`)) return;
  try {
    await api(`/api/plan?name=${encodeURIComponent(current)}`, { method: "DELETE" });
  } catch (error) {
    return say(error.message, true);
  }
  const gone = current;
  plan = null;
  current = "";
  savedText = "";
  $("editor").hidden = true;
  markDirty();
  await refresh();
  say(`deleted ${gone}`);
});

$("add-run").addEventListener("click", () => {
  const placed = suggestRun();
  plan.runs.push({
    name: "next",
    hand: placed.hand,
    start: placed.start,
    repeat: false,
    stages: [stage()],
  });
  selected = { run: plan.runs.length - 1, stage: 0 };
  renderRuns();
  schedulePreview();
});

$("play").addEventListener("click", async () => {
  if (playing) return;
  const play = $("play");
  playing = true;
  play.disabled = true;
  play.textContent = "Playing…";
  try {
    if (!(await save())) return;
    await loadPreview();
    $("report").textContent = "playing…";
    $("caption").textContent = "running the seed…";
    $("expert-now").textContent = "";
    const body = await api("/api/play", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: current, seed: Number($("seed").value), out: $("out").value }),
    });
    $("score").textContent = body.score || `progress ${body.progress}`;
    const saved = body.saved ? `\nsaved ${body.saved}` : "";
    $("report").textContent = [`${body.score}\n${body.reason}  ${body.seconds}s${saved}`, expertRuns(body.film)]
      .filter(Boolean)
      .join("\n");
    showFilm(body.film);
    say(body.reason === "kept" ? `kept seed ${body.seed}` : body.reason);
  } catch (error) {
    say(error.message, true);
  } finally {
    playing = false;
    play.disabled = false;
    play.textContent = "Play seed";
  }
});

$("random-seed").addEventListener("click", () => {
  $("seed").value = String(Math.floor(Math.random() * 2 ** 31));
  if (plan) schedulePreview();
});

$("zoom-in").addEventListener("click", () => room.zoomBy(0.8));
$("zoom-out").addEventListener("click", () => room.zoomBy(1.25));
$("reset-view").addEventListener("click", () => room.resetView());
$("labels").addEventListener("change", () => room.setLabels($("labels").checked));

$("editor").addEventListener("change", () => {
  try {
    readSettings();
  } catch {
    // a bad vary line is reported by its own handler
  }
  remember();
});
$("editor").addEventListener("input", () => markDirty());

window.addEventListener("beforeunload", (event) => {
  if (!dirty()) return;
  event.preventDefault();
  event.returnValue = "";
});

$("scene").addEventListener("click", async () => {
  try {
    readSettings();
    $("report").textContent = "reading the room…";
    const body = await api("/api/scene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task: plan.task,
        fields: plan.fields,
        seed: Number($("seed").value),
        hand: plan.hand,
      }),
    });
    const lines = [`finger reach ${body.reach} m`, ""];
    for (const item of body.bodies) {
      const color = item.color ? ` ${item.color}` : "";
      lines.push(`${item.kind}\t${item.name}${color}\t${item.x} ${item.y} ${item.z}`);
    }
    $("report").textContent = lines.join("\n");
    say("");
  } catch (error) {
    say(error.message, true);
  }
});

$("refresh-room").addEventListener("click", () => {
  loadPreview().catch((error) => say(error.message, true));
});

$("view-yaw").addEventListener("input", () => {
  const item = currentStage();
  if (!item) return;
  item.yaw_offset = formatOffset(Number($("view-yaw").value), item.yaw_offset);
  $("view-yaw-read").textContent = String(readOffset(item.yaw_offset).center);
  const node = document.querySelector(
    `[data-run="${selected.run}"][data-stage="${selected.stage}"][data-key="yaw_offset"]`,
  );
  if (node) node.value = String(item.yaw_offset);
  room.setYaw(selected.run, selected.stage, readOffset(item.yaw_offset).center, item.yaw);
});

$("task").addEventListener("change", () => {
  if (!plan) return;
  plan.task = $("task").value;
  plan.fields = {};
  renderFields().then(() => schedulePreview()).catch((error) => say(error.message, true));
});
$("vary").addEventListener("change", () => {
  if (!plan) return;
  try {
    plan.vary = readVary($("vary").value);
    say("");
    schedulePreview();
  } catch (error) {
    say(error.message, true);
  }
});
for (const id of ["hand", "seed"]) {
  $(id).addEventListener("change", () => {
    if (plan) schedulePreview();
  });
}
$("scrub").addEventListener("input", () => {
  room.seek(Number($("scrub").value));
});
$("replay").addEventListener("click", () => room.replay());

window.addEventListener("keydown", (event) => {
  const tag = document.activeElement?.tagName;
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  const command = event.ctrlKey || event.metaKey;
  const key = event.key.toLowerCase();
  if (plan && command && key === "s") {
    event.preventDefault();
    save().catch((error) => say(error.message, true));
    return;
  }
  if (plan && command && !typing && (key === "z" || key === "y")) {
    event.preventDefault();
    if (key === "y" || event.shiftKey) redo();
    else undo();
    return;
  }
  if (!plan || typing || command) return;
  const item = currentStage();
  if (!item) return;
  const step = event.shiftKey ? 0.001 : 0.005;
  let dx = 0;
  let dy = 0;
  let dz = 0;
  if (event.key === "ArrowUp") dx = step;
  else if (event.key === "ArrowDown") dx = -step;
  else if (event.key === "ArrowRight") dy = step;
  else if (event.key === "ArrowLeft") dy = -step;
  else if (event.key === "PageUp") dz = step;
  else if (event.key === "PageDown") dz = -step;
  else return;
  event.preventDefault();
  if (item.frame === "home") return;
  const offset = {
    x: Math.round((readOffset(item.x).center + dx) * 10000) / 10000,
    y: Math.round((readOffset(item.y).center + dy) * 10000) / 10000,
    z: Math.round((readOffset(item.z).center + dz) * 10000) / 10000,
  };
  writeOffset(selected.run, selected.stage, offset);
  room.setOffset(selected.run, selected.stage, offset.x, offset.y, offset.z);
  schedulePreview();
});

api("/api/tasks").then(({ tasks, experts: names }) => {
  if (names?.length) experts = names;
  for (const name of tasks) {
    const option = document.createElement("option");
    option.textContent = name;
    $("task").append(option);
  }
  return refresh();
}).catch((error) => say(error.message, true));
