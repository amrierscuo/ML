"use strict";
// The six models of the Python scripts, written from scratch so that they can be trained one step at a time.
// Same settings as scikit-learn. Every model has: unit, count, done, step() and predict(x), the score of class 1 from 0 to 1.

const Models = (() => {
  const sum = values => values.reduce((a, b) => a + b, 0);
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const sigmoid = x => 1 / (1 + Math.exp(-x));

  // Repeatable random numbers (mulberry32)
  function random(seed) {
    return () => {
      seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  function shuffle(values, rnd) {
    for (let i = values.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [values[i], values[j]] = [values[j], values[i]];
    }
    return values;
  }

  // Same data as the scripts: labels from three thresholds, one row in ten without values,
  // 30% kept for the test, gaps filled with the training average, then every index on the same scale
  function makeData(n, rnd) {
    const normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    const rows = Array.from({ length: n }, (_, i) => {
      const x = [0.6, 0.4, 0.5, 0.3, 0.7].map(center => center + 0.1 * normal());
      return { x, y: +(x[0] < 0.5 || x[1] > 0.5 || x[2] < 0.4), empty: i % 10 === 0 };
    });
    const train = [], test = [];
    for (const label of [0, 1]) {
      const group = shuffle(rows.filter(row => row.y === label), rnd), cut = Math.round(group.length * 0.3);
      test.push(...group.slice(0, cut));
      train.push(...group.slice(cut));
    }
    shuffle(train, rnd);
    const full = train.filter(row => !row.empty);
    const mean = [0, 1, 2, 3, 4].map(j => sum(full.map(row => row.x[j])) / full.length);
    const std = mean.map((m, j) => Math.sqrt(sum(full.map(row => (row.x[j] - m) ** 2)) / train.length));
    const scale = x => x.map((value, j) => (value - mean[j]) / std[j]);
    for (const row of rows) row.z = row.empty ? [0, 0, 0, 0, 0] : scale(row.x);
    return { train, test, mean, scale };
  }

  // Inverse and log-determinant, by Gauss-Jordan elimination
  function invert(matrix) {
    const n = matrix.length, a = matrix.map((row, i) => [...row, ...row.map((_, j) => +(i === j))]);
    let logDet = 0;
    for (let i = 0; i < n; i++) {
      let p = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(a[r][i]) > Math.abs(a[p][i])) p = r;
      [a[i], a[p]] = [a[p], a[i]];
      const pivot = a[i][i];
      logDet += Math.log(Math.abs(pivot));
      for (let c = 0; c < 2 * n; c++) a[i][c] /= pivot;
      for (let r = 0; r < n; r++) if (r !== i) {
        const f = a[r][i];
        for (let c = 0; c < 2 * n; c++) a[r][c] -= f * a[i][c];
      }
    }
    return { inverse: a.map(row => row.slice(n)), logDet };
  }

  // FLDA and QDA have a direct formula: they learn by looking at one more sample at each step
  function discriminant(X, y, quadratic) {
    const d = X[0].length, seen = [0, 0];
    const mean = [Array(d).fill(0), Array(d).fill(0)];
    const scatter = [0, 1].map(() => Array.from({ length: d }, () => Array(d).fill(0)));
    let score = () => 0.5;
    const model = {
      unit: "samples", total: X.length, count: 0, done: false,
      step() {
        const x = X[model.count], c = y[model.count];
        seen[c]++;
        const before = x.map((v, j) => v - mean[c][j]);
        mean[c] = mean[c].map((m, j) => m + before[j] / seen[c]);
        const after = x.map((v, j) => v - mean[c][j]);
        for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) scatter[c][i][j] += before[i] * after[j];
        model.count++;
        model.done = model.count === X.length;
        if (Math.min(...seen) > d + 2) fit();
      },
      predict: x => score(x),
    };
    function fit() {
      const n = seen[0] + seen[1];
      const parts = quadratic
        ? [0, 1].map(c => invert(scatter[c].map(row => row.map(v => v / (seen[c] - 1)))))
        : Array(2).fill(invert(scatter[0].map((row, i) => row.map((v, j) => (v + scatter[1][i][j]) / (n - 2)))));
      const value = (x, c) => {
        const diff = x.map((v, j) => v - mean[c][j]);
        return Math.log(seen[c] / n) - 0.5 * parts[c].logDet - 0.5 * dot(diff, parts[c].inverse.map(row => dot(row, diff)));
      };
      score = x => sigmoid(value(x, 1) - value(x, 0));
    }
    return model;
  }

  // Logistic regression: gradient descent, with the L2 penalty of scikit-learn (C = 1)
  function logistic(X, y) {
    const d = X[0].length;
    let w = Array(d).fill(0), b = 0;
    const size = 1 / (1 + 0.25 * sum(X.map(x => 1 + dot(x, x))) / 2);
    const model = {
      unit: "iterations", count: 0, done: false,
      step() {
        const g = [...w];
        let gb = 0;
        X.forEach((x, i) => {
          const error = sigmoid(dot(w, x) + b) - y[i];
          for (let j = 0; j < d; j++) g[j] += error * x[j];
          gb += error;
        });
        w = w.map((v, j) => v - size * g[j]);
        b -= size * gb;
        model.count++;
        model.done = Math.max(Math.abs(gb), ...g.map(Math.abs)) < 0.01 || model.count === 1000;
      },
      predict: x => sigmoid(dot(w, x) + b),
    };
    return model;
  }

  // Random forest: one tree more at each step, on samples drawn with repetition, two indices tried at each split
  function forest(X, y, rnd) {
    const n = X.length, d = X[0].length, trees = [];
    function grow(rows) {
      const ones = rows.reduce((s, i) => s + y[i], 0);
      if (ones === 0 || ones === rows.length) return { p: ones ? 1 : 0 };
      let best = null, tried = 0;
      for (const j of shuffle([...Array(d).keys()], rnd)) {
        if (tried >= 2 && best) break;
        tried++;
        const sorted = [...rows].sort((a, b) => X[a][j] - X[b][j]);
        let left = 0;
        for (let k = 1; k < sorted.length; k++) {
          left += y[sorted[k - 1]];
          const low = X[sorted[k - 1]][j], high = X[sorted[k]][j];
          if (high - low < 1e-7) continue;
          const right = ones - left, m = sorted.length - k;
          const impurity = left * (k - left) / k + right * (m - right) / m; // Gini
          if (!best || impurity < best.impurity) best = { impurity, j, cut: (low + high) / 2 };
        }
      }
      if (!best) return { p: ones / rows.length };
      return { j: best.j, cut: best.cut, low: grow(rows.filter(i => X[i][best.j] <= best.cut)), high: grow(rows.filter(i => X[i][best.j] > best.cut)) };
    }
    const model = {
      unit: "trees", total: 100, count: 0, done: false, trees,
      step() {
        trees.push(grow(Array.from({ length: n }, () => Math.floor(rnd() * n))));
        model.count++;
        model.done = model.count === 100;
      },
      one(tree, x) {
        while (tree.p === undefined) tree = x[tree.j] <= tree.cut ? tree.low : tree.high;
        return tree.p;
      },
      predict: x => trees.length ? sum(trees.map(tree => model.one(tree, x))) / trees.length : 0.5,
    };
    return model;
  }

  // Support vector machine with RBF kernel (C = 1, gamma = 1/5): each step corrects the two samples that break the rules most
  function svm(X, y) {
    const n = X.length, gamma = 1 / X[0].length;
    const kernel = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.exp(-gamma * s); };
    const K = X.map(a => Float64Array.from(X, b => kernel(a, b)));
    const t = y.map(label => label ? 1 : -1), alpha = new Float64Array(n), G = new Float64Array(n).fill(-1);
    let b = 0;
    const model = {
      unit: "iterations", count: 0, done: false,
      step() {
        let i = -1, j = -1, up = -Infinity, low = Infinity;
        for (let k = 0; k < n; k++) {
          const v = -t[k] * G[k];
          if ((t[k] > 0 ? alpha[k] < 1 : alpha[k] > 0) && v > up) { up = v; i = k; }
          if ((t[k] > 0 ? alpha[k] > 0 : alpha[k] < 1) && v < low) low = v;
        }
        if (up - low < 1e-3) { model.done = true; return; }
        let gain = 0;
        for (let k = 0; k < n; k++) {
          const v = -t[k] * G[k];
          if ((t[k] > 0 ? alpha[k] > 0 : alpha[k] < 1) && v < up) {
            const value = (up - v) ** 2 / Math.max(1e-12, 2 - 2 * K[i][k]);
            if (value > gain) { gain = value; j = k; }
          }
        }
        let move = (up + t[j] * G[j]) / Math.max(1e-12, 2 - 2 * K[i][j]);
        move = Math.min(move, t[i] > 0 ? 1 - alpha[i] : alpha[i], t[j] > 0 ? alpha[j] : 1 - alpha[j]);
        alpha[i] = Math.min(1, Math.max(0, alpha[i] + t[i] * move));
        alpha[j] = Math.min(1, Math.max(0, alpha[j] - t[j] * move));
        for (let k = 0; k < n; k++) G[k] += t[k] * move * (K[i][k] - K[j][k]);
        b = (up + low) / 2;
        model.count++;
        if (model.count === 20000) model.done = true;
      },
      // Distance from the border, squeezed between 0 and 1: not a real probability
      predict(x) {
        let s = b;
        for (let k = 0; k < n; k++) if (alpha[k] > 0) s += alpha[k] * t[k] * kernel(X[k], x);
        return sigmoid(2 * s);
      },
    };
    return model;
  }

  // Neural network: 100 hidden units (ReLU), Adam, batches of at most 200 samples; stops when the loss no longer improves
  function network(X, y, rnd) {
    const n = X.length, d = X[0].length, h = 100, size = h * d + h + h + 1; // weights, biases, output weights, output bias
    const w = new Float64Array(size), g = new Float64Array(size), m = new Float64Array(size), v = new Float64Array(size), hidden = new Float64Array(h);
    const U = h * d, O = U + h, B = O + h;
    const first = Math.sqrt(6 / (d + h)), second = Math.sqrt(2 / (h + 1));
    for (let k = 0; k < size; k++) w[k] = (2 * rnd() - 1) * (k < O ? first : second);
    let updates = 0, best = Infinity, waiting = 0;
    const order = [...Array(n).keys()], batch = Math.min(200, n);
    function forward(x) {
      let out = w[B];
      for (let k = 0; k < h; k++) {
        let s = w[U + k];
        for (let j = 0; j < d; j++) s += w[k * d + j] * x[j];
        hidden[k] = s > 0 ? s : 0;
        out += hidden[k] * w[O + k];
      }
      return sigmoid(out);
    }
    const model = {
      unit: "epochs", count: 0, done: false,
      step() {
        shuffle(order, rnd);
        let loss = 0;
        for (let start = 0; start < n; start += batch) {
          const rows = order.slice(start, start + batch);
          g.fill(0);
          for (const i of rows) {
            const p = forward(X[i]), error = p - y[i];
            loss -= Math.log(Math.max(1e-12, y[i] ? p : 1 - p));
            g[B] += error;
            for (let k = 0; k < h; k++) if (hidden[k] > 0) {
              g[O + k] += error * hidden[k];
              const e = error * w[O + k];
              g[U + k] += e;
              for (let j = 0; j < d; j++) g[k * d + j] += e * X[i][j];
            }
          }
          updates++;
          const rate = 0.001 * Math.sqrt(1 - 0.999 ** updates) / (1 - 0.9 ** updates);
          for (let k = 0; k < size; k++) {
            const penalty = k < U || (k >= O && k < B) ? 1e-4 * w[k] : 0;
            const slope = (g[k] + penalty) / rows.length;
            m[k] = 0.9 * m[k] + 0.1 * slope;
            v[k] = 0.999 * v[k] + 0.001 * slope * slope;
            w[k] -= rate * m[k] / (Math.sqrt(v[k]) + 1e-8);
          }
        }
        loss /= n;
        waiting = loss > best - 1e-4 ? waiting + 1 : 0;
        best = Math.min(best, loss);
        model.count++;
        model.done = waiting > 10 || model.count === 1000;
      },
      predict: forward,
    };
    return model;
  }

  function create(data, rnd) {
    const X = data.train.map(row => row.z), y = data.train.map(row => row.y);
    return {
      "FLDA": discriminant(X, y, false),
      "QDA": discriminant(X, y, true),
      "Logistic Regression": logistic(X, y),
      "Random Forest": forest(X, y, rnd),
      "SVM": svm(X, y),
      "Neural Network": network(X, y, rnd),
    };
  }

  return { random, makeData, create };
})();

if (typeof module !== "undefined") module.exports = Models;
