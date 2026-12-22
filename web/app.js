"use strict";
// The training is live: models.js trains the six models while the page draws them.
// RESULTS comes from script 3, FIELDS from script 4.

const $ = id => document.getElementById(id);
const percent = x => (100 * x).toFixed(1) + "%";
const ZERO = [31, 111, 196], ONE = [217, 102, 31], MIDDLE = [240, 240, 238];
const WIDTH = 320, HEIGHT = 240; // of the drawn plane, before the screen's pixel ratio
const GRID = 32;
const NDVI = [0.3, 0.9], WSI = [0.1, 0.7];
const NAMES = ["FLDA", "QDA", "Logistic Regression", "Random Forest", "SVM", "Neural Network"];

function el(tag, attributes = {}, text = "") {
  const svg = ["svg", "line", "circle", "path", "text", "rect", "image"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

/* ---- tooltip ---- */

function tip(node, text) {
  const show = event => {
    const box = node.getBoundingClientRect();
    const x = event.clientX ?? box.left + box.width / 2, y = event.clientY ?? box.top;
    const content = typeof text === "function" ? text(x, y) : text;
    $("tip").hidden = !content;
    $("tip").textContent = content;
    $("tip").style.left = Math.max(4, Math.min(x + 12, innerWidth - $("tip").offsetWidth - 4)) + "px";
    $("tip").style.top = (y + 18 + $("tip").offsetHeight > innerHeight ? y - $("tip").offsetHeight - 8 : y + 18) + "px";
  };
  node.addEventListener("pointermove", show);
  node.addEventListener("pointerdown", show);
  node.addEventListener("focus", show);
  node.addEventListener("pointerleave", () => $("tip").hidden = true);
  node.addEventListener("blur", () => $("tip").hidden = true);
}

/* ---- training ---- */

const xOf = ndvi => (ndvi - NDVI[0]) / (NDVI[1] - NDVI[0]) * WIDTH;
const yOf = wsi => (WSI[1] - wsi) / (WSI[1] - WSI[0]) * HEIGHT;

const views = NAMES.map(name => {
  const box = el("article", { class: "model" });
  const top = el("div", { class: "row" }), bottom = el("div", { class: "row" });
  const step = el("span"), accuracy = el("b"), canvas = el("canvas", { class: "plane", role: "img", "aria-label": `Prediction of ${name} by NDVI and WSI` });
  top.append(el("h2", {}, name), step);
  const wrong = el("span");
  bottom.append(wrong, accuracy);
  const spark = el("svg", { class: "spark", viewBox: "0 0 300 40", preserveAspectRatio: "none", "aria-hidden": "true" });
  const base = el("line", { x1: 0, x2: 300, stroke: "#55665a", "stroke-width": 1.5, "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke" });
  const line = el("path", { fill: "none", stroke: "#2f8a35", "stroke-width": 2, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round" });
  spark.append(base, line);
  box.append(top, canvas, bottom, spark);
  $("models").append(box);
  const small = el("canvas");
  small.width = small.height = GRID;
  const view = { name, box, step, wrong, accuracy, canvas, base, line, small };
  tip(canvas, (x, y) => {
    const area = canvas.getBoundingClientRect();
    const u = (x - area.left) / area.width, v = (y - area.top) / area.height;
    if (u < 0 || u > 1 || v < 0 || v > 1) return "";
    const score = view.plane[Math.round(v * (GRID - 1)) * GRID + Math.round(u * (GRID - 1))];
    return `Predicts class ${score > 0.5 ? 1 : 0} (${score.toFixed(2)})\nNDVI ${(NDVI[0] + u * (NDVI[1] - NDVI[0])).toFixed(2)}, WSI ${(WSI[1] - v * (WSI[1] - WSI[0])).toFixed(2)}`;
  });
  return view;
});

const sparkY = accuracy => 38 - (Math.max(0.3, accuracy) - 0.3) / 0.7 * 36;
let seed = 42, data, playing = false, before = 0;

function start() {
  const rnd = Models.random(seed), n = +$("samples").value;
  data = Models.makeData(n, rnd);
  const models = Models.create(data, rnd), train = data.train.length;
  // The other three indices stay at their average, which is 0 after scaling
  data.plane = Array.from({ length: GRID * GRID }, (_, i) => {
    const z = data.scale([NDVI[0] + i % GRID / (GRID - 1) * (NDVI[1] - NDVI[0]), WSI[1] - Math.floor(i / GRID) / (GRID - 1) * (WSI[1] - WSI[0]), ...data.mean.slice(2)]);
    return z;
  });
  const ones = data.test.filter(row => row.y).length / data.test.length;
  data.baseline = Math.max(ones, 1 - ones);
  // Steps for each second at normal speed: every model takes about a quarter of a minute
  const rates = { "FLDA": train / 14, "QDA": train / 14, "Logistic Regression": 7, "Random Forest": 7, "SVM": train / 14, "Neural Network": 65 };
  for (const view of views) {
    Object.assign(view, { model: models[view.name], rate: rates[view.name], owed: 0, history: [], plane: new Float64Array(GRID * GRID).fill(0.5), scores: new Float64Array(data.test.length).fill(0.5) });
    view.box.classList.remove("done");
    view.base.setAttribute("y1", sparkY(data.baseline));
    view.base.setAttribute("y2", sparkY(data.baseline));
    show(view);
  }
  $("trainingNote").textContent = `${train} training samples, ${data.test.length} test samples, all invented. `
    + `Each panel shows NDVI (left to right) and WSI (bottom to top) with the other three indices at their average. Orange points inside the blue corner have a low CCI, which this view can't show. `
    + `One sample in ten has no values and isn't drawn. The dashed line under each panel is the accuracy of always answering the most common class, ${percent(data.baseline)}.`;
  setPlaying(true);
}

// Scores of the plane and of the test samples. The forest only adds the vote of its new trees.
function evaluate(view) {
  const { model } = view;
  if (model.trees) {
    const old = view.trees = view.history.length ? view.trees : 0;
    for (const [target, rows] of [[view.plane, data.plane], [view.scores, data.test.map(row => row.z)]]) {
      rows.forEach((z, i) => {
        let votes = old ? target[i] * old : 0;
        for (let k = old; k < model.trees.length; k++) votes += model.one(model.trees[k], z);
        target[i] = votes / model.trees.length;
      });
    }
    view.trees = model.trees.length;
  } else {
    data.plane.forEach((z, i) => view.plane[i] = model.predict(z));
    data.test.forEach((row, i) => view.scores[i] = model.predict(row.z));
  }
  view.history.push([model.count, data.test.filter((row, i) => row.y === +(view.scores[i] > 0.5)).length / data.test.length]);
}

function show(view) {
  const { model, history } = view, last = history[history.length - 1];
  view.step.textContent = `${model.count}${model.total ? " of " + model.total : ""} ${model.unit}`;
  view.accuracy.textContent = last ? percent(last[1]) : "";
  view.wrong.textContent = last ? `Test: ${Math.round((1 - last[1]) * data.test.length)} of ${data.test.length} wrong` : "Test";
  const end = Math.max(model.count, model.done ? 0 : model.total || view.rate * 14);
  view.line.setAttribute("d", history.map(([count, value], i) => `${i ? "L" : "M"}${(count / end * 300).toFixed(1)} ${sparkY(value).toFixed(1)}`).join(""));
  view.box.classList.toggle("done", model.done);
  paint(view);
}

function paint(view) {
  const { canvas, small, model } = view;
  const pixels = small.getContext("2d").createImageData(GRID, GRID);
  view.plane.forEach((score, i) => {
    // From class 0 to class 1, through grey where the model is undecided
    const end = score < 0.5 ? ZERO : ONE, amount = Math.abs(score - 0.5) * 1.1;
    for (let k = 0; k < 3; k++) pixels.data[4 * i + k] = MIDDLE[k] + (end[k] - MIDDLE[k]) * amount;
    pixels.data[4 * i + 3] = 255;
  });
  small.getContext("2d").putImageData(pixels, 0, 0);

  const width = Math.round((canvas.clientWidth || WIDTH) * Math.min(3, devicePixelRatio || 1));
  if (canvas.width !== width) {
    canvas.width = width;
    canvas.height = Math.round(width * HEIGHT / WIDTH);
  }
  const g = canvas.getContext("2d");
  g.setTransform(canvas.width / WIDTH, 0, 0, canvas.height / HEIGHT, 0, 0);
  // The grid points sit on the borders of the plane, so half a cell is cut on each side
  g.drawImage(small, 0.5, 0.5, GRID - 1, GRID - 1, 0, 0, WIDTH, HEIGHT);

  g.strokeStyle = "#18211a";
  g.lineWidth = 1.5;
  g.setLineDash([6, 4]);
  g.beginPath();
  g.moveTo(xOf(0.5), HEIGHT);
  g.lineTo(xOf(0.5), yOf(0.5));
  g.lineTo(WIDTH, yOf(0.5));
  g.stroke();
  g.setLineDash([]);

  // FLDA and QDA look at one sample after the other: the ones still to come are faint
  const seen = model.unit === "samples" ? model.count : Infinity;
  const r = data.train.length > 200 ? 2.6 : 3.8;
  g.strokeStyle = "#fff";
  g.lineWidth = data.train.length > 200 ? 0.8 : 1.5;
  data.train.forEach((row, i) => {
    if (row.empty) return;
    const x = xOf(row.x[0]), y = yOf(row.x[1]), d = r * 1.3;
    g.globalAlpha = i < seen ? 1 : 0.18;
    g.beginPath();
    if (row.y) { g.moveTo(x, y - d); g.lineTo(x + d, y); g.lineTo(x, y + d); g.lineTo(x - d, y); g.closePath(); }
    else g.arc(x, y, r, 0, 7);
    g.fillStyle = row.y ? "#d9661f" : "#1f6fc4";
    g.fill();
    g.stroke();
  });
  g.globalAlpha = 1;
}

function setPlaying(value) {
  if (value && !playing) { before = 0; requestAnimationFrame(tick); }
  playing = value;
  $("play").textContent = playing ? "Pause" : "Continue";
}

function tick(now) {
  if (!playing) return;
  const elapsed = before ? Math.min(0.1, (now - before) / 1000) : 0;
  before = now;
  for (const view of views) {
    if (view.model.done) continue;
    view.owed += elapsed * view.rate * $("speed").value;
    const limit = performance.now() + 10; // a slow phone trains more slowly, but the page stays responsive
    let steps = 0;
    while (view.owed >= 1 && !view.model.done && performance.now() < limit) { view.model.step(); view.owed--; steps++; }
    view.owed = Math.min(view.owed, 1);
    if (steps) { evaluate(view); show(view); }
  }
  if (views.every(view => view.model.done)) {
    setPlaying(false);
    $("play").textContent = "Train again";
  } else requestAnimationFrame(tick);
}

$("play").onclick = () => views.every(view => view.model.done) ? start() : setPlaying(!playing);
$("again").onclick = start;
$("fresh").onclick = () => { seed = Math.floor(Math.random() * 1e9); start(); };
$("samples").onchange = start;
addEventListener("resize", () => { views.forEach(paint); drawResults(); });

/* ---- results ---- */

const { models, ceiling, baseline, sizes, features } = RESULTS;

const mistakes = value => Math.round(100 * (1 - value));

// One square for each sample, so the accuracy can be seen instead of read
function drawHundreds(target, scores) {
  target.replaceChildren(...scores.map(([name, value]) => {
    const box = el("figure"), svg = el("svg", { viewBox: "0 0 99 99", role: "img", "aria-label": `${name}: ${mistakes(value)} mistakes in 100` });
    for (let i = 0; i < 100; i++) svg.append(el("rect", { x: i % 10 * 10, y: Math.floor(i / 10) * 10, width: 9, height: 9, rx: 1.5, fill: i < mistakes(value) ? "#b3261e" : "#cbe3c6" }));
    const caption = el("figcaption", {}, name);
    caption.prepend(el("b", {}, `${mistakes(value)} wrong`));
    box.append(svg, caption);
    return box;
  }));
}

function describeResults() {
  const ranked = [...models].sort((a, b) => b.mean - a.mean).map(model => [model.name, model.mean]);
  drawHundreds($("hundreds"), [["Best possible", ceiling], ...ranked, ["Always the most common class", baseline]]);
  const [first, ...others] = ranked;
  $("gapNote").textContent = `${first[0]} gets ${mistakes(first[1])} samples in 100 wrong, the others ${mistakes(others[0][1])} to ${mistakes(others[others.length - 1][1])}. A statistical test on ${RESULTS.runs} splits says chance is an unlikely explanation.`;
}

function drawAccuracy() {
  const width = $("accuracy").clientWidth || 480, left = 130, right = 56, row = 32;
  const narrow = width - left - right < 220, height = models.length * row + (narrow ? 64 : 46); // on a phone the two names need a line each
  const x = value => left + (value - 0.5) / 0.5 * (width - left - right);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height });
  const bottom = models.length * row + 6;
  for (const value of [0.5, 0.6, 0.7, 0.8, 0.9, 1]) {
    svg.append(el("line", { x1: x(value), x2: x(value), y1: 0, y2: bottom, stroke: "#dfe8dc" }));
    svg.append(el("text", { x: x(value), y: bottom + 16, "text-anchor": "middle" }, Math.round(value * 100) + "%"));
  }
  [[baseline, "Most common class"], [ceiling, "Highest possible"]].forEach(([value, name], i) => {
    svg.append(el("line", { x1: x(value), x2: x(value), y1: 0, y2: bottom, stroke: "#55665a", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
    svg.append(el("text", { x: x(value), y: bottom + 34 + (narrow ? 18 * i : 0), "text-anchor": "middle" }, `${name} ${percent(value)}`));
  });
  [...models].sort((a, b) => b.mean - a.mean).forEach((model, i) => {
    const y = i * row + row / 2 + 3;
    svg.append(el("text", { x: 0, y: y + 4, class: "strong" }, model.name));
    svg.append(el("line", { x1: x(model.mean - model.std), x2: x(Math.min(1, model.mean + model.std)), y1: y, y2: y, stroke: "#2f8a35", "stroke-width": 2, "stroke-linecap": "round" }));
    svg.append(el("circle", { cx: x(model.mean), cy: y, r: 5.5, fill: "#2f8a35", stroke: "#fcfefb", "stroke-width": 2 }));
    svg.append(el("text", { x: width, y: y + 4, "text-anchor": "end", class: "strong" }, percent(model.mean)));
    const hit = el("rect", { x: left, y: y - row / 2, width: width - left, height: row, fill: "transparent", tabindex: 0, "aria-label": `${model.name} ${percent(model.mean)}` });
    tip(hit, `${percent(model.mean)} ± ${(100 * model.std).toFixed(1)} points\n${model.name}`);
    svg.append(hit);
  });
  $("accuracy").replaceChildren(svg);
}

function drawCurves() {
  $("curves").replaceChildren(...models.map((model, m) => {
    const box = el("div"), width = 180, height = 132, left = 32, top = 8, bottom = 108;
    const x = i => left + i / (sizes.length - 1) * (width - left - 8), y = value => bottom - (value - 0.7) / 0.3 * (bottom - top);
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Accuracy of ${model.name} with more training samples` });
    for (const value of [0.7, 0.8, 0.9, 1]) {
      svg.append(el("line", { x1: left, x2: width, y1: y(value), y2: y(value), stroke: "#dfe8dc" }));
      svg.append(el("text", { x: left - 5, y: y(value) + 4, "text-anchor": "end" }, String(Math.round(value * 100))));
    }
    svg.append(el("line", { x1: left, x2: width, y1: y(ceiling), y2: y(ceiling), stroke: "#55665a", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
    svg.append(el("path", { d: model.curve.map((v, i) => `${i ? "L" : "M"}${x(i)} ${y(v)}`).join(""), fill: "none", stroke: "#2f8a35", "stroke-width": 2, "stroke-linejoin": "round" }));
    model.curve.forEach((value, i) => {
      svg.append(el("circle", { cx: x(i), cy: y(value), r: 4, fill: "#2f8a35", stroke: "#fcfefb", "stroke-width": 1.5 }));
      const hit = el("rect", { x: x(i) - 14, y: top, width: 28, height: bottom - top, fill: "transparent" });
      tip(hit, `${percent(value)}\n${sizes[i]} training samples`);
      svg.append(hit);
    });
    svg.append(el("text", { x: left, y: height - 6 }, String(sizes[0])));
    svg.append(el("text", { x: width, y: height - 6, "text-anchor": "end" }, String(sizes[sizes.length - 1])));
    box.append(el("h3", {}, model.name), svg);
    return box;
  }));
}

function table(target, heads, rows, style) {
  const head = el("thead"), body = el("tbody"), line = el("tr");
  heads.forEach(text => line.append(el("th", { scope: "col" }, text)));
  head.append(line);
  for (const [name, values] of rows) {
    const tr = el("tr");
    tr.append(el("th", { scope: "row" }, name));
    values.forEach(value => {
      const td = el("td", {}, (100 * value).toFixed(1).replace("-0.0", "0.0"));
      if (style) style(td, value);
      tr.append(td);
    });
    body.append(tr);
  }
  target.replaceChildren(head, body);
}

function drawResults() {
  if ($("results").hidden) return;
  drawAccuracy();
  drawCurves();
}

describeResults();
$("accuracyNote").textContent = `Average of ${RESULTS.runs} random splits. Each line covers one standard deviation on either side.`;
$("curveNote").textContent = `Accuracy (%) with ${sizes[0]} to ${sizes[sizes.length - 1]} training samples, tested on 5000 new ones. The dashed line is the highest possible, ${percent(ceiling)}: one sample in ten has no values, so its class can only be guessed.`;

const most = Math.max(...models.flatMap(model => model.importance));
table($("importance"), ["", ...features], models.map(m => [m.name, m.importance]), (td, value) => {
  const amount = Math.max(0, value) / most; // one green, from almost white to dark
  td.style.background = `rgb(${[242, 248, 240].map((c, k) => Math.round(c + ([35, 110, 42][k] - c) * amount)).join(",")})`;
  if (amount > 0.6) td.style.color = "#fff";
});
table($("curveTable"), ["Accuracy (%)", ...sizes.map(String)], models.map(m => [m.name, m.curve]));

/* ---- real fields ---- */

const PHOTO = "satellite.webp";

function drawFields() {
  const ranked = [...FIELDS.models].sort((a, b) => b.accuracy - a.accuracy);
  const wrongIn = index => FIELDS.map.filter(([, truth, answers]) => +answers[index] !== truth).length;
  const maps = ["Satellite", "Declared by the farmers", ""].map(title => {
    const box = el("figure"), caption = el("figcaption", {}, title);
    const svg = el("svg", { viewBox: "0 0 1000 1000", role: "img", "aria-label": title });
    svg.append(el("image", { href: PHOTO, width: 1000, height: 1000 }));
    const paths = FIELDS.map.map(([, , , , d], i) => el("path", { d, "data-field": i }));
    svg.append(...paths);
    box.append(caption, svg);
    return { box, caption, svg, paths };
  });
  const [satellite, declared, answered] = maps;
  FIELDS.map.forEach(([, truth], i) => {
    satellite.paths[i].setAttribute("class", "clear");
    declared.paths[i].setAttribute("class", truth ? "potato" : "other");
  });
  $("maps").replaceChildren(...maps.map(map => map.box));

  let chosen;
  function choose(name) {
    chosen = FIELDS.models.findIndex(model => model.name === name);
    FIELDS.map.forEach(([, truth, answers], i) => {
      const answer = +answers[chosen];
      answered.paths[i].setAttribute("class", answer !== truth ? "wrong" : answer ? "potato" : "other");
    });
    answered.caption.textContent = `${name}: ${wrongIn(chosen)} of ${FIELDS.map.length} wrong`;
    answered.svg.setAttribute("aria-label", answered.caption.textContent);
    for (const button of $("choices").children) button.setAttribute("aria-pressed", button.dataset.name === name);
  }
  $("choices").replaceChildren(...ranked.map(({ name }) => {
    const button = el("button", { type: "button", "data-name": name }, name);
    button.onclick = () => choose(name);
    return button;
  }));
  choose(ranked[0].name);

  // The field under the pointer is outlined in all three maps
  let current = -1;
  const outline = i => {
    if (i === current) return;
    for (const map of maps) {
      map.paths[current]?.classList.remove("here");
      map.paths[i]?.classList.add("here");
    }
    current = i;
  };
  for (const map of maps) {
    tip(map.svg, (x, y) => {
      const i = document.elementFromPoint(x, y)?.dataset?.field ?? -1;
      outline(+i);
      if (i < 0) return "";
      const [crop, truth, answers, values] = FIELDS.map[i], answer = +answers[chosen];
      return `${crop}\n${FIELDS.models[chosen].name} says ${answer ? "potatoes" : "another crop"}: ${answer === truth ? "right" : "wrong"}\n${FIELDS.features.slice(0, 3).map((name, k) => `${name} ${values[k].toFixed(2)}`).join(", ")}`;
    });
    map.svg.addEventListener("pointerleave", () => outline(-1));
  }

  const total = FIELDS.fields.toLocaleString("en");
  $("fieldsNote").textContent = `${FIELDS.map.length} real fields in the Noordoostpolder, the Netherlands, about 5 by 5 km, seen by the Sentinel\u20112 satellite on 12 June 2025. The models learned from the fields around this area and had never seen these.`;
  $("zonesNote").textContent = `All ${total} fields, split into ${FIELDS.zones} zones. Each zone is judged by models trained on the others.`;
  $("worksNote").textContent = `${ranked[0].name} is right on ${100 - mistakes(ranked[0].accuracy)} fields in 100, from five numbers measured by the satellite. Always answering "no potatoes" would be right on ${100 - mistakes(FIELDS.baseline)}.`;
  drawHundreds($("fieldHundreds"), [...ranked.map(model => [model.name, model.accuracy]), ["Always \"no potatoes\"", FIELDS.baseline]]);
  table($("fieldTable"), ["%", "Accuracy", "Spread between zones", "Potato fields found"], ranked.map(m => [m.name, [m.accuracy, m.std, m.found]]));
}
drawFields();

/* ---- tabs ---- */

const tabs = ["Training", "Results", "Fields"];
function open(name) {
  for (const tab of tabs) {
    $("tab" + tab).setAttribute("aria-selected", tab === name);
    $("tab" + tab).tabIndex = tab === name ? 0 : -1;
    $(tab.toLowerCase()).hidden = tab !== name;
  }
  if (name !== "Training") setPlaying(false);
  drawResults();
}
tabs.forEach((name, i) => {
  $("tab" + name).onclick = () => open(name);
  $("tab" + name).onkeydown = event => {
    if (!event.key.startsWith("Arrow")) return;
    const next = tabs[(i + (event.key === "ArrowLeft" || event.key === "ArrowUp" ? tabs.length - 1 : 1)) % tabs.length];
    open(next);
    $("tab" + next).focus();
  };
});

open("Training");
start();
