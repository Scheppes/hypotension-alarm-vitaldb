/* demo_engine.js  --  phase 10: compute the features and run the main model in the browser
 * ============================================================================
 * Plain JS, no dependencies, no network calls. One global:
 *
 *   window.__engine.scoreCase(csvText, meta) -> {t, score, features, events, map, sec0, sec1}
 *
 *   csvText  a VitalDB-format CSV, one row per second (sec / ART_MBP / ART_SBP / ART_DBP / HR /
 *            PLETH_SPO2 / ETCO2 / BT; extra columns are fine, missing columns are fine, empty = missing)
 *   meta     {age, sex, height, weight, bmi, asa, emop, department, optype, ane_type, anestart, casestart}
 *   returns  t        candidate judgement times (seconds)
 *            score    sigmoid(raw), the same scale as score_gbt in results/phase3_scores_val.parquet
 *            features the 170-dim model input per time (133 numeric + 17 indicators + 20 one-hot)
 *            events   hypotension runs [[start_sec, end_sec, min_map], ...] (used by the page ledger)
 *            map      MAP every 5 s (used by the left panel; missing is NaN)
 *
 * The feature rules follow src/02_build_features.py line by line (_prefix / window_stats /
 * window_max / window_count / case_features); the preprocessing before the model follows
 * build_matrix in src/07_phase3_train.py. Two deliberate details:
 *   1) the 133 numeric columns in features.parquet are float32, so every float64 value computed
 *      here is rounded to float32 (Math.fround) before it enters the model - that is bit-identical
 *      to what Python reads back from the parquet. The 17 imputed cells use the float64 median from
 *      medians (Python fills them the same way, without rounding).
 *   2) sklearn's trees: a leaf has left = right = 0 and an internal node always has two different
 *      children, so left === right means leaf. NaN goes to missing_go_to_left.
 */
(function (global) {
"use strict";

var WINDOWS = [60, 180, 300, 600];
var SIGNALS = [["MAP", "ART_MBP"], ["SBP", "ART_SBP"], ["DBP", "ART_DBP"], ["HR", "HR"],
               ["SPO2", "PLETH_SPO2"], ["ETCO2", "ETCO2"], ["BT", "BT"]];
var MIN_POINTS = 10;
var MIN_MAP_VALID = 300;
var SLOPE_PER_MIN = 60;
var INPUT_WINDOW = 600, INPUT_MIN_VALID = 300, MIN_REMAINING = 300, MIN_MAP_AT_T = 65;

var MODEL = null;

function num(v) { return (v === null || v === undefined) ? NaN : Number(v); }
function isNa(x) { return x !== x; }

function getModel() {
  if (MODEL) { return MODEL; }
  var el = document.getElementById("model-json");
  if (!el) { throw new Error("model-json block not found"); }
  var m = JSON.parse(el.textContent);
  var idx = {}, i;
  for (i = 0; i < m.numeric_columns.length; i++) { idx[m.numeric_columns[i]] = i; }
  m.num_index = idx;

  m.trees_flat = m.trees.map(function (t) {
    var a = new Float64Array(t.nodes.length * 6), j;
    for (j = 0; j < t.nodes.length; j++) {
      a[j * 6] = t.nodes[j][0]; a[j * 6 + 1] = t.nodes[j][1]; a[j * 6 + 2] = t.nodes[j][2];
      a[j * 6 + 3] = t.nodes[j][3]; a[j * 6 + 4] = t.nodes[j][4]; a[j * 6 + 5] = t.nodes[j][5];
    }
    return a;
  });
  MODEL = m;
  return m;
}

/* ---------------------------------------------------------------- CSV */
function parseCsv(text) {
  var lines = String(text).replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  var head = -1, i, j, k, cells, nrow, pos = {}, s;
  for (i = 0; i < lines.length; i++) {
    if (lines[i].replace(/^\s+|\s+$/g, "") !== "") { head = i; break; }
  }
  if (head < 0) { throw new Error("the file is empty"); }
  cells = lines[head].split(",");
  for (j = 0; j < cells.length; j++) {
    k = cells[j].replace(/^\s+|\s+$/g, "").replace(/^"|"$/g, "");
    pos[k] = j;
  }
  if (pos.sec === undefined) { throw new Error("no sec column in the header"); }
  var rows = [];
  for (i = head + 1; i < lines.length; i++) {
    if (lines[i].replace(/^\s+|\s+$/g, "") === "") { continue; }
    rows.push(lines[i]);
  }
  nrow = rows.length;
  if (!nrow) { throw new Error("the file has a header but no rows"); }
  var sec = new Float64Array(nrow), cols = {};
  for (k = 0; k < SIGNALS.length; k++) { cols[SIGNALS[k][0]] = new Float64Array(nrow); }
  for (i = 0; i < nrow; i++) {
    cells = rows[i].split(",");
    s = cells[pos.sec];
    sec[i] = (s === undefined || s === "") ? NaN : Number(s.replace(/^"|"$/g, ""));
    for (k = 0; k < SIGNALS.length; k++) {
      j = pos[SIGNALS[k][1]];
      s = (j === undefined) ? undefined : cells[j];
      cols[SIGNALS[k][0]][i] = (s === undefined || s === "") ? NaN : Number(s.replace(/^"|"$/g, ""));
    }
  }
  return {sec: sec, cols: cols, n: nrow};
}

/* ---------------------------------------------------------------- prefix sums / window stats */
/* six prefix sums, accumulated one element at a time exactly like numpy's cumsum */
function prefix(v, secf) {
  var n = v.length;
  var pc = new Float64Array(n + 1), ps = new Float64Array(n + 1), pq = new Float64Array(n + 1),
      psx = new Float64Array(n + 1), psxx = new Float64Array(n + 1), psxy = new Float64Array(n + 1);
  var ac = 0, as = 0, aq = 0, asx = 0, asxx = 0, asxy = 0, i, x, s;
  for (i = 0; i < n; i++) {
    x = v[i];
    if (x === x) {                       /* missing values do not contribute: same as numpy's where(ok, ., 0) */
      s = secf[i];
      ac += 1; as += x; aq += x * x;
      asx += s; asxx += s * s; asxy += s * x;
    }
    pc[i + 1] = ac; ps[i + 1] = as; pq[i + 1] = aq;
    psx[i + 1] = asx; psxx[i + 1] = asxx; psxy[i + 1] = asxy;
  }
  return [pc, ps, pq, psx, psxx, psxy];
}

function statsInto(pref, idx, w, outMean, outStd, outSlope) {
  var pc = pref[0], ps = pref[1], pq = pref[2], psx = pref[3], psxx = pref[4], psxy = pref[5];
  for (var k = 0; k < idx.length; k++) {
    var i = idx[k], lo = i - w + 1, hi = i + 1;
    if (lo < 0) { lo = 0; }
    var cnt = pc[hi] - pc[lo];
    var cs = cnt > 0 ? cnt : 1;
    var s = ps[hi] - ps[lo], q = pq[hi] - pq[lo];
    var sx = psx[hi] - psx[lo], sxx = psxx[hi] - psxx[lo], sxy = psxy[hi] - psxy[lo];
    var mean = s / cs;
    var vm = cs - 1; if (vm < 1) { vm = 1; }
    var varr = (q - s * s / cs) / vm;
    var std = Math.sqrt(varr > 0 ? varr : 0);
    var den = cs * sxx - sx * sx;
    var slope = den !== 0 ? (cs * sxy - sx * s) / den * SLOPE_PER_MIN : NaN;
    var ok = cnt >= MIN_POINTS;
    outMean[k] = ok ? mean : NaN;
    outStd[k] = ok ? std : NaN;
    outSlope[k] = ok ? slope : NaN;
  }
}

function rollInto(v, idx, w, out, wantMax) {
  for (var k = 0; k < idx.length; k++) {
    var i = idx[k], lo = i - w + 1;
    if (lo < 0) { lo = 0; }
    var best = wantMax ? -Infinity : Infinity, cnt = 0, j, x;
    for (j = lo; j <= i; j++) {
      x = v[j];
      if (x === x) { cnt += 1; if (wantMax ? (x > best) : (x < best)) { best = x; } }
    }
    out[k] = cnt >= MIN_POINTS ? best : NaN;
  }
}

function countInto(pc, idx, w, out) {
  for (var k = 0; k < idx.length; k++) {
    var i = idx[k], lo = i - w + 1;
    if (lo < 0) { lo = 0; }
    out[k] = pc[i + 1] - pc[lo];
  }
}

function medianOfFirst(v, n) {
  var vals = [], i;
  for (i = 0; i < v.length && vals.length < n; i++) { if (v[i] === v[i]) { vals.push(v[i]); } }
  if (vals.length < n) { return NaN; }
  vals.sort(function (a, b) { return a - b; });
  return (vals[n / 2 - 1] + vals[n / 2]) / 2;      /* n = 300: elements 149 and 150, zero-based */
}

/* ---------------------------------------------------------------- features of one case */
function caseFeatures(sec, cols, meta) {
  var n = sec.length, i, k, j, w;
  var mbp = cols.MAP;
  var nValid = 0;
  for (i = 0; i < n; i++) { if (mbp[i] === mbp[i]) { nValid += 1; } }
  if (nValid < MIN_MAP_VALID) { return null; }

  var s0 = sec[0];
  var secf = new Float64Array(n);
  for (i = 0; i < n; i++) { secf[i] = sec[i]; }

  var lastValid = -Infinity;
  for (i = n - 1; i >= 0; i--) { if (mbp[i] === mbp[i]) { lastValid = sec[i]; break; } }

  /* candidate times and the three exclusions: every 30 s from second 600 */
  var tmax = Math.floor(sec[n - 1]);
  var cands = [], idxAll = [], t;
  for (t = 600; t <= tmax; t += 30) { cands.push(t); idxAll.push(t - s0); }
  var mapPref = prefix(mbp, secf);
  var cntIn = new Float64Array(cands.length);
  countInto(mapPref[0], idxAll, INPUT_WINDOW, cntIn);
  var keepT = [], keepI = [];
  for (k = 0; k < cands.length; k++) {
    var ii = idxAll[k];
    if (ii < 0 || ii >= n) { continue; }
    if (cntIn[k] < INPUT_MIN_VALID) { continue; }            /* (a) fewer than 300 s of valid MAP in the last 600 s */
    if (lastValid - cands[k] < MIN_REMAINING) { continue; }  /* (b) fewer than 300 s left after this moment */
    var vat = mbp[ii];
    if (!(vat !== vat) && vat < MIN_MAP_AT_T) { continue; }  /* (c) MAP is already below 65 mmHg at this moment */
    keepT.push(cands[k]); keepI.push(ii);
  }
  if (!keepT.length) { return null; }

  var m = keepT.length;
  var idx = new Int32Array(m);
  for (k = 0; k < m; k++) { idx[k] = keepI[k]; }

  var f = {};
  var mean = new Float64Array(m), std = new Float64Array(m), slp = new Float64Array(m), mn = new Float64Array(m);

  for (k = 0; k < SIGNALS.length; k++) {
    var key = SIGNALS[k][0], v = cols[key];
    var pref = prefix(v, secf);
    for (j = 0; j < WINDOWS.length; j++) {
      w = WINDOWS[j];
      statsInto(pref, idx, w, mean, std, slp);
      rollInto(v, idx, w, mn, false);
      f[key + "_w" + w + "_mean"] = mean.slice();
      f[key + "_w" + w + "_min"] = mn.slice();
      f[key + "_w" + w + "_std"] = std.slice();
      f[key + "_w" + w + "_slope"] = slp.slice();
    }
    if (key === "MAP" || key === "HR" || key === "SPO2") {
      countInto(pref[0], idx, 600, mn);
      var miss = new Float64Array(m);
      for (i = 0; i < m; i++) {
        var den = Math.min(idx[i] + 1, 600);
        miss[i] = 1 - mn[i] / den;
      }
      f[key + "_missing_frac_w600"] = miss;
    }
  }

  /* MAP_w600_max (600 s window; missing when fewer than 10 valid points) */
  var mx = new Float64Array(m);
  rollInto(mbp, idx, 600, mx, true);
  f.MAP_w600_max = mx.slice();

  /* pulse pressure: SBP - DBP, only when both exist in that second */
  var pp = new Float64Array(n), sbp = cols.SBP, dbp = cols.DBP;
  for (i = 0; i < n; i++) { pp[i] = (sbp[i] === sbp[i] && dbp[i] === dbp[i]) ? sbp[i] - dbp[i] : NaN; }
  var ppPref = prefix(pp, secf);
  statsInto(ppPref, idx, 300, mean, std, slp);
  f.PP_w300_mean = mean.slice();
  f.PP_w300_std = std.slice();

  /* derived */
  var m600 = f.MAP_w600_mean, m60 = f.MAP_w60_mean, s600 = f.MAP_w600_std;
  var cv = new Float64Array(m), drop = new Float64Array(m);
  for (i = 0; i < m; i++) {
    cv[i] = (!(m600[i] !== m600[i]) && m600[i] > 0) ? s600[i] / m600[i] : NaN;
    drop[i] = m60[i] - m600[i];
  }
  f.MAP_cv_w600 = cv;
  f.MAP_drop_from_w600 = drop;

  /* MAP_below70 / 75: seconds below the level in the 600 s window (missing seconds do not count) */
  var levels = [["70", 70], ["75", 75]];
  for (k = 0; k < levels.length; k++) {
    var below = new Float64Array(n);
    for (i = 0; i < n; i++) { below[i] = (mbp[i] === mbp[i] && mbp[i] < levels[k][1]) ? 1 : 0; }
    var bpref = prefix(below, secf);
    var bc = new Float64Array(m);
    countInto(bpref[1], idx, 600, bc);          /* below is 0/1, so use the sum prefix (ps) */
    f["MAP_below" + levels[k][0] + "_sec_w600"] = bc;
  }

  /* baseline: median of the earliest 300 valid MAP values; a row gets it only once 300 are in hand */
  var base = medianOfFirst(mbp, MIN_MAP_VALID);
  var nUpto = new Float64Array(m);
  for (i = 0; i < m; i++) { nUpto[i] = mapPref[0][idx[i] + 1]; }
  var baseRow = new Float64Array(m), minus = new Float64Array(m);
  for (i = 0; i < m; i++) {
    baseRow[i] = nUpto[i] >= MIN_MAP_VALID ? base : NaN;
    minus[i] = f.MAP_w300_mean[i] - baseRow[i];
  }
  f.MAP_baseline = baseRow;
  f.MAP_minus_baseline_w300 = minus;

  /* time columns and background columns */
  var an = num(meta.anestart), cs = num(meta.casestart);
  var off = (isNa(an) || isNa(cs)) ? NaN : (an - cs) / 60;
  var tRec = new Float64Array(m), tOff = new Float64Array(m), tAne = new Float64Array(m);
  for (i = 0; i < m; i++) {
    tRec[i] = keepT[i] / 60;
    tOff[i] = off;
    tAne[i] = keepT[i] / 60 - off;
  }
  f.minutes_since_record_start = tRec;
  f.anestart_offset_min = tOff;
  f.minutes_since_anestart = tAne;
  f.age = num(meta.age);
  f.height = num(meta.height);
  f.weight = num(meta.weight);
  f.bmi = num(meta.bmi);
  f.asa = num(meta.asa);
  f.emop = num(meta.emop);

  return {t: keepT, f: f, m: m};
}

/* ---------------------------------------------------------------- model input */
/* most entries of f are arrays (one value per candidate time); the background ones are scalars */
function cellOf(f, name, i) {
  var v = f[name];
  if (v === undefined) { return NaN; }
  return (typeof v === "number") ? v : v[i];
}

function inputInto(f, i, meta, M, out) {
  var j, k, v, c, numc = M.numeric_columns;
  for (j = 0; j < numc.length; j++) {
    v = cellOf(f, numc[j], i);
    out[j] = (v === v) ? Math.fround(v) : NaN;      /* the parquet stores float32 */
  }
  k = numc.length;
  for (j = 0; j < M.imputed_columns.length; j++) {
    c = M.imputed_columns[j];
    v = out[M.num_index[c]];
    out[k] = (v !== v) ? 1 : 0;
    if (v !== v) { out[M.num_index[c]] = M.medians[c]; }
    k += 1;
  }
  for (j = k; j < out.length; j++) { out[j] = 0; }   /* zero the one-hot block first: a category unseen in training leaves all of them 0 */
  /* the one-hot columns are named "column=category" (see build_matrix), so split column_order
     itself instead of relying on the key order of categories in the JSON */
  for (j = k; j < M.column_order.length; j++) {
    c = M.column_order[j];
    var eq = c.indexOf("=");
    out[j] = (meta[c.slice(0, eq)] === c.slice(eq + 1)) ? 1 : 0;
  }
}

function rawOf(row, M) {
  var raw = M.baseline, trees = M.trees_flat, i, nd, j, o, x, step;
  for (i = 0; i < trees.length; i++) {
    nd = trees[i];
    j = 0;
    for (step = 0; step < 64; step++) {
      o = j * 6;
      if (nd[o + 3] === nd[o + 4]) { raw += nd[o + 5]; break; }   /* leaf */
      x = row[nd[o]];
      if (x !== x) { j = nd[o + 2] ? nd[o + 3] : nd[o + 4]; }     /* NaN goes to missing_go_to_left */
      else { j = x <= nd[o + 1] ? nd[o + 3] : nd[o + 4]; }
    }
  }
  return raw;
}

/* ---------------------------------------------------------------- hypotension runs (for the page ledger) */
function eventsOf(sec, mbp) {
  var out = [], i = 0, n = sec.length, j, lo, minv;
  while (i < n) {
    if (!(mbp[i] === mbp[i] && mbp[i] < MIN_MAP_AT_T)) { i += 1; continue; }
    lo = i;
    while (i < n && mbp[i] === mbp[i] && mbp[i] < MIN_MAP_AT_T) { i += 1; }
    if (i - lo >= 60) {
      minv = Infinity;
      for (j = lo; j < i; j++) { if (mbp[j] < minv) { minv = mbp[j]; } }
      out.push([Number(sec[lo]), Number(sec[i - 1]), minv]);
    }
  }
  return out;
}

/* ---------------------------------------------------------------- public entry point */
function scoreCase(csvText, meta) {
  var M = getModel();
  var data = parseCsv(csvText);
  var sec = data.sec, cols = data.cols, n = data.n, i;
  var t = [], score = [], features = [], mapv = [];
  for (i = 0; i < n; i++) {
    if (sec[i] % 5 === 0) { mapv.push([sec[i], cols.MAP[i]]); }
  }
  var res = caseFeatures(sec, cols, meta || {});
  if (res) {
    var row = new Array(M.column_order.length), raw;
    for (i = 0; i < res.m; i++) {
      inputInto(res.f, i, meta || {}, M, row);
      raw = rawOf(row, M);
      t.push(res.t[i]);
      score.push(1 / (1 + Math.exp(-raw)));
      features.push(row.slice());
    }
  }
  return {t: t, score: score, features: features, events: eventsOf(sec, cols.MAP),
          map: mapv, sec0: n ? Number(sec[0]) : 0, sec1: n ? Number(sec[n - 1]) : 0};
}

global.__engine = {
  scoreCase: scoreCase,
  version: "10-1",
  info: function () {
    var M = getModel();
    return {format: M.format, trees: M.trees.length, columns: M.column_order.length};
  }
};
})(window);
