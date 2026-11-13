// viewer for the synth detective runs
// shows the sounds from runs/ (or any dropped folder of wav files),
// one sound (A) or two on top of each other (A and B)

var samples = [];   // { id, path, name, group, sr, data, dur, peak, rms }
var visible = [];   // indices into samples that pass the filter, in list order
var selA = -1;
var selB = -1;
var run = null;     // results.json from run.py, null if we only have plain wav files
var view = null;    // { t0, t1 } in seconds when zoomed in, null = whole sound
var opts = { win: 1024, scale: 'log', range: 80, bMode: 'spec' };

var hover = null;   // { key, t, y }
var drag = null;    // { key, x, t0, t1 }
var audioCtx = null;
var playing = null; // { src, key, t0, started, len }
var nextId = 1;

// plot margins in css pixels
var ML = 54;   // left, frequency labels
var MR = 10;
var WH = 46;   // waveform strip
var GAP = 6;
var MB = 20;   // bottom, time labels
var DIFF_DB = 30;

var $ = function (id) { return document.getElementById(id); };

var panels = {};
['a', 'b'].forEach(function (key) {
  var el = $(key === 'a' ? 'panelA' : 'panelB');
  panels[key] = {
    key: key,
    el: el,
    plot: el.querySelector('.plot'),
    base: el.querySelector('.base'),
    over: el.querySelector('.over'),
    pix: null, cols: 0, rows: 0, pw: 0, sh: 0, isDiff: false
  };
});


// ---------- loading files ----------

async function addFiles(files) {
  var list = Array.prototype.slice.call(files);
  for (var i = 0; i < list.length; i++) {
    var f = list[i];
    if (f.name === 'results.json') {
      try { run = JSON.parse(await f.text()); } catch (e) { console.log('bad results.json'); }
      continue;
    }
    if (!/\.(wav|wave|flac|mp3|ogg|aif|aiff|m4a)$/i.test(f.name)) continue;
    var path = f.webkitRelativePath || f.fullPath || f.name;
    if (samples.some(function (s) { return s.path === path; })) continue;

    var buf = await f.arrayBuffer();
    var res = null;
    try { res = readWav(buf); } catch (e) { res = null; }
    if (!res) {
      // not a plain wav. let the browser decode it (this resamples to the output rate)
      try {
        var ctx = getCtx();
        var ab = await ctx.decodeAudioData(buf);
        var mono = new Float32Array(ab.length);
        for (var c = 0; c < ab.numberOfChannels; c++) {
          var ch = ab.getChannelData(c);
          for (var n = 0; n < ab.length; n++) mono[n] += ch[n] / ab.numberOfChannels;
        }
        res = { sr: ab.sampleRate, data: mono };
      } catch (e) {
        console.log('could not read ' + path);
        continue;
      }
    }
    if (res.data.length === 0) continue;

    var peak = 0, sq = 0;
    for (var k = 0; k < res.data.length; k++) {
      var v = Math.abs(res.data[k]);
      if (v > peak) peak = v;
      sq += v * v;
    }
    var slash = path.lastIndexOf('/');
    samples.push({
      id: nextId++,
      path: path,
      name: path.slice(slash + 1),
      group: slash < 0 ? '' : path.slice(0, slash),
      sr: res.sr,
      data: res.data,
      dur: res.data.length / res.sr,
      peak: 20 * Math.log10(peak + 1e-10),
      rms: 10 * Math.log10(sq / res.data.length + 1e-20)
    });
  }

  attachRun();
  var a = samples[selA], b = samples[selB];
  samples.sort(function (x, y) {
    if (x.order !== y.order) return x.order - y.order;
    return x.path.localeCompare(y.path, undefined, { numeric: true });
  });
  selA = samples.indexOf(a);
  selB = samples.indexOf(b);
  if (selA < 0 && samples.length) selA = 0;
  refresh();
}

// connect every sample to its entry in results.json (by file name)
function attachRun() {
  samples.forEach(function (s) { s.tid = -1; s.run = null; s.order = 99999; });
  if (!run) return;
  run.targets.forEach(function (t, ti) {
    samples.forEach(function (s) {
      if (s.name === t.file) { s.tid = ti; s.order = ti * 100; }
      t.runs.forEach(function (r, ri) {
        if (s.name === r.file) { s.tid = ti; s.run = r; s.order = ti * 100 + ri + 1; }
      });
    });
  });
}

// when the page comes from a local server the runs folder is loaded straight away
async function loadRunsFolder() {
  var base = '../runs/';
  try {
    var res = await fetch(base + 'results.json');
    if (!res.ok) return;
    run = await res.json();
  } catch (e) {
    return; // opened as a file, or no runs yet. dropping a folder still works
  }
  var names = [];
  run.targets.forEach(function (t) {
    names.push(t.file);
    t.runs.forEach(function (r) { names.push(r.file); });
  });
  var files = names.map(function (name) {
    return {
      name: name,
      fullPath: 'runs/' + name,
      arrayBuffer: function () { return fetch(base + name).then(function (r) { return r.arrayBuffer(); }); }
    };
  });
  $('empty').firstElementChild.textContent = 'loading ' + files.length + ' sounds';
  await addFiles(files);
}

function realValue(i, x) {
  var p = run.params[i];
  return p.log ? p.lo * Math.pow(p.hi / p.lo, x) : p.lo + (p.hi - p.lo) * x;
}

function fmtParam(i, x) {
  var v = realValue(i, x);
  var u = run.params[i].unit;
  if (u === 's') return (v * 1000).toFixed(0) + ' ms';
  if (u === 'Hz') return v.toFixed(0) + ' Hz';
  return v.toFixed(2);
}

// a dropped folder has to be walked by hand
async function filesFromDrop(dt) {
  var entries = [];
  var plain = [];
  for (var i = 0; i < dt.items.length; i++) {
    var en = dt.items[i].webkitGetAsEntry ? dt.items[i].webkitGetAsEntry() : null;
    if (en) entries.push(en);
    else if (dt.items[i].kind === 'file') plain.push(dt.items[i].getAsFile());
  }
  var out = plain;

  async function walk(entry, dir) {
    if (entry.isFile) {
      var file = await new Promise(function (ok, fail) { entry.file(ok, fail); });
      file.fullPath = dir + file.name;
      out.push(file);
    } else if (entry.isDirectory) {
      var reader = entry.createReader();
      while (true) {
        var batch = await new Promise(function (ok, fail) { reader.readEntries(ok, fail); });
        if (!batch.length) break;
        for (var j = 0; j < batch.length; j++) await walk(batch[j], dir + entry.name + '/');
      }
    }
  }
  for (var e = 0; e < entries.length; e++) await walk(entries[e], '');
  return out;
}


// ---------- sample list ----------

function fmtDur(d) {
  return d.toFixed(d < 10 ? 2 : 1) + ' s';
}

function renderList() {
  var q = $('filter').value.toLowerCase();
  var list = $('list');
  list.innerHTML = '';
  visible = [];

  var groups = {};
  samples.forEach(function (s) { groups[s.group] = 1; });
  var showGroups = run || Object.keys(groups).length > 1;
  var last = null;

  samples.forEach(function (s, i) {
    if (q && s.path.toLowerCase().indexOf(q) < 0) return;
    visible.push(i);
    // with a run the list is grouped by target, otherwise by folder
    var grp = s.group || '.';
    if (run) {
      grp = 'other files';
      if (s.tid >= 0) {
        var t = run.targets[s.tid];
        grp = t.id + '   pitch ' + fmtParam(0, t.true[0]);
      }
    }
    if (showGroups && grp !== last) {
      var g = document.createElement('div');
      g.className = 'group';
      g.textContent = grp;
      list.appendChild(g);
      last = grp;
    }
    var row = document.createElement('div');
    row.className = 'item' + (i === selA ? ' isA' : '') + (i === selB ? ' isB' : '');
    row.title = s.path;
    var mark = document.createElement('span');
    mark.className = 'mark';
    mark.textContent = i === selA ? 'A' : i === selB ? 'B' : '';
    var name = document.createElement('span');
    name.className = 'name';
    name.textContent = s.tid < 0 ? s.name : s.run ? s.run.name.replace(/_/g, ' ') : 'target';
    var dur = document.createElement('span');
    dur.className = 'dur';
    dur.textContent = s.run ? 'err ' + s.run.param_error.toFixed(2) : fmtDur(s.dur);
    row.appendChild(mark);
    row.appendChild(name);
    row.appendChild(dur);
    row.onclick = function (e) {
      if (e.shiftKey) setB(i); else choose(i);
    };
    list.appendChild(row);
  });

  var cur = list.querySelector('.isA');
  if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: 'nearest' });
}

// a plain click. a search result is always shown under its own target.
function choose(i) {
  var s = samples[i];
  if (!s.run) { setA(i); return; }
  var target = -1;
  samples.forEach(function (x, k) { if (x.tid === s.tid && !x.run) target = k; });
  if (target < 0) { setA(i); return; }
  stop();
  if (target !== selA) view = null;
  selA = target;
  selB = i;
  refresh();
}

function setA(i) {
  if (i === selA) return;
  stop();
  if (i === selB) selB = -1;
  selA = i;
  view = null;
  refresh();
}

function setB(i) {
  if (i === selA) return;
  stop();
  selB = (i === selB) ? -1 : i;
  view = null;
  refresh();
}

function statsText(s) {
  return s.sr + ' Hz   ' + s.dur.toFixed(3) + ' s   peak ' + s.peak.toFixed(1) + ' dB   rms ' + s.rms.toFixed(1) + ' dB';
}

function refresh() {
  renderList();
  var has = selA >= 0;
  $('empty').hidden = has;
  panels.a.el.hidden = !has;
  panels.b.el.hidden = !(has && selB >= 0);
  if (!has) return;

  panels.a.el.querySelector('.pname').textContent = samples[selA].name;
  panels.a.el.querySelector('.pstats').textContent = statsText(samples[selA]);
  if (selB >= 0) {
    panels.b.el.querySelector('.pname').textContent = samples[selB].name;
    panels.b.el.querySelector('.pstats').textContent = statsText(samples[selB]);
  }
  $('modeSpec').className = opts.bMode === 'spec' ? 'on' : '';
  $('modeDiff').className = opts.bMode === 'diff' ? 'on' : '';
  setReadout();
  renderInfo();
  drawAll();
}


// ---------- settings table and loss curve ----------

function renderInfo() {
  var el = $('info');
  var a = samples[selA];
  if (!run || !a || a.tid < 0) { el.hidden = true; return; }
  el.hidden = false;
  var t = run.targets[a.tid];
  var b = selB >= 0 ? samples[selB].run : null;

  // columns: the two methods on the main loss, plus whatever is selected as B
  var cols = t.runs.filter(function (r) { return r.loss === 'multiscale'; });
  if (b && cols.indexOf(b) < 0) cols.push(b);

  var h = '<table><tr><th></th><th>true</th>';
  cols.forEach(function (r) {
    h += '<th' + (r === b ? ' class="sel"' : '') + '>' + r.name.replace(/_/g, ' ') + '</th>';
  });
  h += '</tr>';
  run.params.forEach(function (p, i) {
    h += '<tr><td>' + p.name.replace('_', ' ') + '</td><td>' + fmtParam(i, t.true[i]) + '</td>';
    cols.forEach(function (r) {
      var off = Math.abs(r.params[i] - t.true[i]) > 0.15;
      h += '<td' + (off ? ' class="off"' : '') + '>' + fmtParam(i, r.params[i]) + '</td>';
    });
    h += '</tr>';
  });
  h += '<tr class="gap"><td>param error</td><td></td>';
  cols.forEach(function (r) { h += '<td>' + r.param_error.toFixed(3) + '</td>'; });
  h += '</tr>';
  Object.keys(cols[0].scores).forEach(function (k) {
    h += '<tr><td>' + k + '</td><td></td>';
    cols.forEach(function (r) { h += '<td>' + r.scores[k].toPrecision(3) + '</td>'; });
    h += '</tr>';
  });
  h += '</table>';
  h += '<p>Settings in red are more than 0.15 away from the true value on the 0 to 1 scale. ' +
       'The lower rows are the distance between match and target for each similarity measure.</p>';
  h += '<canvas id="curve"></canvas>';
  h += '<p>Best multi scale loss so far against the number of synth renders (' + run.budget + ' per search).</p>';
  el.innerHTML = h;
  drawCurve(t);
}

function drawCurve(t) {
  var cv = $('curve');
  var dpr = window.devicePixelRatio || 1;
  var w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  var g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);

  var runs = t.runs.filter(function (r) { return r.loss === 'multiscale'; });
  var lo = 1e9, hi = -1e9;
  runs.forEach(function (r) {
    r.history.forEach(function (pt) {
      lo = Math.min(lo, Math.log10(pt[1]));
      hi = Math.max(hi, Math.log10(pt[1]));
    });
  });
  if (hi - lo < 0.05) hi = lo + 0.05;
  var L = 34, R = 34, T = 6, B = 18;
  var xOf = function (n) { return L + n / run.budget * (w - L - R); };
  var yOf = function (v) { return T + (hi - Math.log10(v)) / (hi - lo) * (h - T - B); };

  g.font = '10px Menlo, Consolas, monospace';
  g.fillStyle = '#8c8c8c';
  g.strokeStyle = '#444';
  g.lineWidth = 1;
  g.strokeRect(L + 0.5, T + 0.5, w - L - R, h - T - B);
  g.textBaseline = 'middle';
  g.textAlign = 'right';
  g.fillText(Math.pow(10, hi).toPrecision(2), L - 4, T + 4);
  g.fillText(Math.pow(10, lo).toPrecision(2), L - 4, h - B - 2);
  g.textBaseline = 'top';
  g.textAlign = 'left';
  g.fillText('0', L, h - B + 5);
  g.textAlign = 'right';
  g.fillText(run.budget + ' renders', w - R, h - B + 5);

  runs.forEach(function (r) {
    g.strokeStyle = '#e4e4e4';
    g.setLineDash(r.method === 'grad' ? [4, 3] : []);
    g.beginPath();
    r.history.forEach(function (pt, i) {
      if (i === 0) g.moveTo(xOf(pt[0]), yOf(pt[1])); else g.lineTo(xOf(pt[0]), yOf(pt[1]));
    });
    g.stroke();
    var end = r.history[r.history.length - 1];
    g.setLineDash([]);
    g.fillStyle = '#e4e4e4';
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    g.fillText(r.name, xOf(end[0]) + 4, yOf(end[1]));
  });
}


// ---------- axes ----------

function curView() {
  if (view) return view;
  var d = samples[selA].dur;
  if (selB >= 0) d = Math.max(d, samples[selB].dur);
  return { t0: 0, t1: d };
}

// both panels share one frequency axis so they line up
function freqRange() {
  var sr = samples[selA].sr;
  if (selB >= 0) sr = Math.max(sr, samples[selB].sr);
  return { lo: opts.scale === 'log' ? 30 : 0, hi: sr / 2 };
}

// frac 0 = bottom of the plot, 1 = top
function freqAt(frac) {
  var r = freqRange();
  if (opts.scale === 'log') return r.lo * Math.pow(r.hi / r.lo, frac);
  return r.lo + frac * (r.hi - r.lo);
}

function fracOf(f) {
  var r = freqRange();
  if (opts.scale === 'log') return Math.log(f / r.lo) / Math.log(r.hi / r.lo);
  return (f - r.lo) / (r.hi - r.lo);
}

function niceStep(span, target) {
  var raw = span / target;
  var mag = Math.pow(10, Math.floor(Math.log10(raw)));
  var n = raw / mag;
  return (n < 1.5 ? 1 : n < 3.5 ? 2 : n < 7.5 ? 5 : 10) * mag;
}

function fmtHz(f) {
  if (f >= 1000) return (f / 1000) + 'k';
  return '' + f;
}

var NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

function noteName(f) {
  var m = 69 + 12 * Math.log2(f / 440);
  var n = Math.round(m);
  var cents = Math.round((m - n) * 100);
  return NOTES[((n % 12) + 12) % 12] + (Math.floor(n / 12) - 1) + (cents >= 0 ? ' +' : ' ') + cents + 'c';
}


// ---------- spectrogram ----------

var pixCache = {};
var pixKeys = [];

// dB value for every pixel of the plot, cols x rows, row 0 is the top.
// one fft per pixel column, so the hop size follows the zoom level.
function spectroPixels(s, cols, rows) {
  var v = curView();
  var fr = freqRange();
  var key = [s.id, v.t0, v.t1, opts.win, opts.scale, fr.hi, cols, rows].join('|');
  if (pixCache[key]) return pixCache[key];

  var nfft = Math.max(4096, opts.win);
  var bins = nfft / 2 + 1;
  var spectrum = makeSpectrum(opts.win, nfft);

  // which fft bins fall into each pixel row
  var lo = new Float32Array(rows);
  var hi = new Float32Array(rows);
  for (var r = 0; r < rows; r++) {
    lo[r] = freqAt(1 - (r + 1) / rows) / s.sr * nfft;
    hi[r] = freqAt(1 - r / rows) / s.sr * nfft;
  }

  var out = new Float32Array(cols * rows);
  for (var c = 0; c < cols; c++) {
    var t = v.t0 + (c + 0.5) / cols * (v.t1 - v.t0);
    var db = spectrum(s.data, Math.round(t * s.sr));
    for (r = 0; r < rows; r++) {
      var val;
      if (lo[r] >= bins - 1) {
        val = -200; // above nyquist of this file
      } else if (hi[r] - lo[r] < 1) {
        // pixel is smaller than a bin, interpolate
        var m = (lo[r] + hi[r]) / 2;
        var i = Math.floor(m);
        var w = m - i;
        val = db[i] * (1 - w) + db[Math.min(i + 1, bins - 1)] * w;
      } else {
        // pixel covers several bins, take the loudest so thin partials do not vanish
        val = -200;
        var end = Math.min(Math.floor(hi[r]), bins - 1);
        for (var k = Math.ceil(lo[r]); k <= end; k++) if (db[k] > val) val = db[k];
      }
      out[r * cols + c] = val;
    }
  }

  pixCache[key] = out;
  pixKeys.push(key);
  if (pixKeys.length > 6) delete pixCache[pixKeys.shift()];
  return out;
}

// magma, a few points from the matplotlib colormap
var MAGMA = [
  [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
  [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]
];
var LUT = new Uint8Array(256 * 3);
(function () {
  for (var i = 0; i < 256; i++) {
    var x = i / 255 * (MAGMA.length - 1);
    var j = Math.min(Math.floor(x), MAGMA.length - 2);
    var w = x - j;
    for (var c = 0; c < 3; c++) LUT[i * 3 + c] = Math.round(MAGMA[j][c] * (1 - w) + MAGMA[j + 1][c] * w);
  }
})();

function clampDb(v) {
  return v < -opts.range ? -opts.range : v > 0 ? 0 : v;
}

function paintSpec(img, pix) {
  var d = img.data;
  for (var i = 0; i < pix.length; i++) {
    var x = Math.round((clampDb(pix[i]) + opts.range) / opts.range * 255);
    d[i * 4] = LUT[x * 3];
    d[i * 4 + 1] = LUT[x * 3 + 1];
    d[i * 4 + 2] = LUT[x * 3 + 2];
    d[i * 4 + 3] = 255;
  }
}

// red where A is louder, blue where B is louder, dark where they agree
function paintDiff(img, diff) {
  var d = img.data;
  for (var i = 0; i < diff.length; i++) {
    var x = Math.max(-1, Math.min(1, diff[i] / DIFF_DB));
    var a = Math.abs(x);
    var col = x > 0 ? [240, 96, 72] : [72, 150, 240];
    d[i * 4] = Math.round(14 + (col[0] - 14) * a);
    d[i * 4 + 1] = Math.round(14 + (col[1] - 14) * a);
    d[i * 4 + 2] = Math.round(14 + (col[2] - 14) * a);
    d[i * 4 + 3] = 255;
  }
}

var tmpCanvas = document.createElement('canvas');

function drawPanel(p) {
  var s = samples[p.key === 'a' ? selA : selB];
  if (!s || p.el.hidden) return;

  var dpr = window.devicePixelRatio || 1;
  var w = p.plot.clientWidth;
  var h = p.plot.clientHeight;
  if (w < ML + MR + 20 || h < WH + GAP + MB + 20) return;
  p.base.width = p.over.width = Math.round(w * dpr);
  p.base.height = p.over.height = Math.round(h * dpr);

  var pw = w - ML - MR;       // plot width
  var sy = WH + GAP;          // top of the spectrogram
  var sh = h - sy - MB;       // spectrogram height
  var cols = Math.min(2400, Math.round(pw * dpr));
  var rows = Math.min(1600, Math.round(sh * dpr));
  p.pw = pw; p.sy = sy; p.sh = sh; p.cols = cols; p.rows = rows;

  var v = curView();
  var g = p.base.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  // spectrogram or difference
  var pix = spectroPixels(s, cols, rows);
  p.isDiff = p.key === 'b' && opts.bMode === 'diff';
  tmpCanvas.width = cols;
  tmpCanvas.height = rows;
  var tg = tmpCanvas.getContext('2d');
  var img = tg.createImageData(cols, rows);
  if (p.isDiff) {
    var pa = spectroPixels(samples[selA], cols, rows);
    var diff = new Float32Array(pix.length);
    for (var i = 0; i < pix.length; i++) diff[i] = clampDb(pa[i]) - clampDb(pix[i]);
    paintDiff(img, diff);
    p.pix = diff;
  } else {
    paintSpec(img, pix);
    p.pix = pix;
  }
  tg.putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false;
  g.drawImage(tmpCanvas, ML, sy, pw, sh);

  // waveform, min and max per pixel column
  g.fillStyle = '#1e1e1e';
  g.fillRect(ML, 0, pw, WH);
  g.fillStyle = '#d0d0d0';
  var wc = Math.round(pw * dpr);
  var mid = WH / 2;
  var amp = Math.max(Math.pow(10, s.peak / 20), 1e-6);
  for (var c = 0; c < wc; c++) {
    var n0 = Math.floor((v.t0 + c / wc * (v.t1 - v.t0)) * s.sr);
    var n1 = Math.floor((v.t0 + (c + 1) / wc * (v.t1 - v.t0)) * s.sr);
    if (n1 <= n0) n1 = n0 + 1;
    if (n0 >= s.data.length) break;
    var mn = 1e9, mx = -1e9;
    for (var n = Math.max(n0 - 1, 0); n < n1 && n < s.data.length; n++) {
      if (s.data[n] < mn) mn = s.data[n];
      if (s.data[n] > mx) mx = s.data[n];
    }
    if (mn > mx) continue;
    var y0 = mid - mx / amp * (mid - 2);
    var y1 = mid - mn / amp * (mid - 2);
    g.fillRect(ML + c / dpr, y0, 1 / dpr, Math.max(y1 - y0, 1 / dpr));
  }

  // frequency axis
  g.font = '10px Menlo, Consolas, monospace';
  g.fillStyle = '#8c8c8c';
  g.strokeStyle = '#8c8c8c';
  g.lineWidth = 1;
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  var fr = freqRange();
  var ticks = [];
  if (opts.scale === 'log') {
    [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].forEach(function (f) {
      if (f >= fr.lo && f <= fr.hi) ticks.push(f);
    });
  } else {
    var fs = niceStep(fr.hi, Math.max(3, sh / 70));
    for (var f = 0; f <= fr.hi; f += fs) ticks.push(f);
  }
  ticks.forEach(function (f) {
    var y = sy + (1 - fracOf(f)) * sh;
    g.fillText(fmtHz(f), ML - 8, Math.min(Math.max(y, sy + 5), sy + sh - 4));
    g.beginPath();
    g.moveTo(ML - 4, Math.round(y) + 0.5);
    g.lineTo(ML, Math.round(y) + 0.5);
    g.stroke();
  });
  g.save();
  g.translate(9, sy + sh / 2);
  g.rotate(-Math.PI / 2);
  g.textAlign = 'center';
  g.fillText('Hz', 0, 0);
  g.restore();

  // time axis
  g.textAlign = 'center';
  g.textBaseline = 'top';
  var span = v.t1 - v.t0;
  var ts = niceStep(span, Math.max(3, pw / 90));
  var digits = Math.max(0, Math.min(4, -Math.floor(Math.log10(ts) + 1e-9)));
  for (var t = Math.ceil(v.t0 / ts - 1e-9) * ts; t <= v.t1 + 1e-9; t += ts) {
    var x = ML + (t - v.t0) / span * pw;
    g.fillText(t.toFixed(digits), x, sy + sh + 6);
    g.beginPath();
    g.moveTo(Math.round(x) + 0.5, sy + sh);
    g.lineTo(Math.round(x) + 0.5, sy + sh + 4);
    g.stroke();
  }
  g.textAlign = 'right';
  g.fillText('s', ML - 18, sy + sh + 6);

  drawOver(p);
}

function drawAll() {
  if (selA < 0) return;
  drawPanel(panels.a);
  drawPanel(panels.b);
  updateDist();
}

// how different A and B are in the part that is on screen:
// mean absolute difference of the two spectrograms in dB
function updateDist() {
  if (selB < 0) { $('dist').textContent = ''; return; }
  var p = panels.b;
  if (!p.cols) return;
  var a = spectroPixels(samples[selA], p.cols, p.rows);
  var b = spectroPixels(samples[selB], p.cols, p.rows);
  var sum = 0;
  for (var i = 0; i < a.length; i++) sum += Math.abs(clampDb(a[i]) - clampDb(b[i]));
  $('dist').textContent = 'mean |A - B| = ' + (sum / a.length).toFixed(2) + ' dB';
}


// ---------- cursor, zoom, playhead ----------

function drawOver(p) {
  if (!p.cols) return;
  var dpr = window.devicePixelRatio || 1;
  var g = p.over.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, p.over.width, p.over.height);
  var v = curView();
  var bottom = p.sy + p.sh;
  var xOf = function (t) { return ML + (t - v.t0) / (v.t1 - v.t0) * p.pw; };
  var line = 'rgba(255,255,255,0.75)';

  if (drag) {
    var xa = xOf(Math.min(drag.t0, drag.t1));
    var xb = xOf(Math.max(drag.t0, drag.t1));
    g.fillStyle = 'rgba(255,255,255,0.2)';
    g.fillRect(xa, 0, xb - xa, bottom);
  } else if (hover) {
    // the time line shows in both panels, the frequency line only where the mouse is
    var hx = Math.round(xOf(hover.t)) + 0.5;
    g.strokeStyle = line;
    g.beginPath(); g.moveTo(hx, 0); g.lineTo(hx, WH); g.stroke();
    g.beginPath(); g.moveTo(hx, p.sy); g.lineTo(hx, bottom); g.stroke();
    if (hover.y >= p.sy && hover.y <= bottom) {
      var hy = Math.round(hover.y) + 0.5;
      g.beginPath(); g.moveTo(ML, hy); g.lineTo(ML + p.pw, hy); g.stroke();
    }
  }

  if (playing && playing.key === p.key) {
    var t = playing.t0 + (audioCtx.currentTime - playing.started);
    if (t >= v.t0 && t <= v.t1) {
      var px = xOf(t);
      g.strokeStyle = '#fff';
      g.lineWidth = 1;
      g.beginPath(); g.moveTo(px, 0); g.lineTo(px, WH); g.stroke();
      g.beginPath(); g.moveTo(px, p.sy); g.lineTo(px, bottom); g.stroke();
    }
  }
}

function drawOvers() {
  drawOver(panels.a);
  if (selB >= 0) drawOver(panels.b);
}

function mouseTime(p, e) {
  var r = p.over.getBoundingClientRect();
  var v = curView();
  var f = (e.clientX - r.left - ML) / p.pw;
  f = Math.max(0, Math.min(1, f));
  return v.t0 + f * (v.t1 - v.t0);
}

function setReadout() {
  var el = $('readout');
  var legend = (selB >= 0 && opts.bMode === 'diff')
    ? 'difference: red = A louder, blue = B louder, full colour at ' + DIFF_DB + ' dB' : '';
  if (!hover || selA < 0) { el.textContent = legend; return; }
  var p = panels[hover.key];
  var txt = 't ' + hover.t.toFixed(4) + ' s';
  if (hover.y >= p.sy && hover.y <= p.sy + p.sh && p.pix) {
    var frac = 1 - (hover.y - p.sy) / p.sh;
    var f = freqAt(frac);
    var v = curView();
    var c = Math.min(p.cols - 1, Math.max(0, Math.floor((hover.t - v.t0) / (v.t1 - v.t0) * p.cols)));
    var r = Math.min(p.rows - 1, Math.max(0, Math.floor((1 - frac) * p.rows)));
    var val = p.pix[r * p.cols + c];
    txt += '    f ' + f.toFixed(f < 1000 ? 1 : 0) + ' Hz';
    if (f > 20) txt += '  (' + noteName(f) + ')';
    if (p.isDiff) txt += '    A - B ' + (val >= 0 ? '+' : '') + val.toFixed(1) + ' dB';
    else txt += '    ' + Math.max(val, -199).toFixed(1) + ' dB';
  }
  el.textContent = txt + (legend ? '        ' + legend : '');
}

['a', 'b'].forEach(function (key) {
  var p = panels[key];

  p.over.addEventListener('mousemove', function (e) {
    var r = p.over.getBoundingClientRect();
    hover = { key: key, t: mouseTime(p, e), y: e.clientY - r.top };
    setReadout();
    if (!drag) drawOvers();
  });

  p.over.addEventListener('mouseleave', function () {
    hover = null;
    setReadout();
    drawOvers();
  });

  p.over.addEventListener('mousedown', function (e) {
    if (e.button !== 0) return;
    var t = mouseTime(p, e);
    drag = { key: key, x: e.clientX, t0: t, t1: t };
    e.preventDefault();
  });

  p.over.addEventListener('dblclick', function () {
    view = null;
    drawAll();
  });

  p.el.querySelector('.play').onclick = function () { togglePlay(key); };
});

window.addEventListener('mousemove', function (e) {
  if (!drag) return;
  drag.t1 = mouseTime(panels[drag.key], e);
  drawOvers();
});

window.addEventListener('mouseup', function (e) {
  if (!drag) return;
  var d = drag;
  drag = null;
  var a = Math.min(d.t0, d.t1);
  var b = Math.max(d.t0, d.t1);
  // ignore plain clicks and selections that are too short to be useful
  if (Math.abs(e.clientX - d.x) > 4 && b - a > 0.002) {
    view = { t0: a, t1: b };
    stop();
    drawAll();
  } else {
    drawOvers();
  }
});


// ---------- playback ----------

function getCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}

function stop() {
  if (!playing) return;
  var p = playing;
  playing = null;
  p.src.onended = null;
  try { p.src.stop(); } catch (e) {}
  setPlayLabels();
  drawOvers();
}

// plays the part of the sound that is on screen
function play(key) {
  stop();
  var s = samples[key === 'a' ? selA : selB];
  if (!s) return;
  var ctx = getCtx();
  if (ctx.state === 'suspended') ctx.resume();
  var v = curView();
  var t1 = Math.min(v.t1, s.dur);
  if (t1 <= v.t0) return;

  var buf = ctx.createBuffer(1, s.data.length, s.sr);
  buf.getChannelData(0).set(s.data);
  var src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start(0, v.t0, t1 - v.t0);
  playing = { src: src, key: key, t0: v.t0, started: ctx.currentTime };
  src.onended = function () {
    playing = null;
    setPlayLabels();
    drawOvers();
  };
  setPlayLabels();
  requestAnimationFrame(tick);
}

function togglePlay(key) {
  if (playing && playing.key === key) stop(); else play(key);
}

function tick() {
  if (!playing) return;
  drawOvers();
  requestAnimationFrame(tick);
}

function setPlayLabels() {
  ['a', 'b'].forEach(function (key) {
    panels[key].el.querySelector('.play').textContent = (playing && playing.key === key) ? 'stop' : 'play';
  });
}


// ---------- controls ----------

$('optWin').onchange = function () { opts.win = parseInt(this.value, 10); drawAll(); };
$('optScale').onchange = function () { opts.scale = this.value; drawAll(); };
$('optRange').onchange = function () { opts.range = parseInt(this.value, 10); drawAll(); };
$('modeSpec').onclick = function () { opts.bMode = 'spec'; refresh(); };
$('modeDiff').onclick = function () { opts.bMode = 'diff'; refresh(); };
$('clearB').onclick = function () { stop(); selB = -1; view = null; refresh(); };
$('filter').oninput = renderList;

$('openBtn').onclick = function () { $('folderInput').click(); };
$('folderInput').onchange = function () {
  addFiles(this.files);
  this.value = '';
};

var mainEl = document.querySelector('main');
window.addEventListener('dragover', function (e) {
  e.preventDefault();
  mainEl.classList.add('dragover');
});
window.addEventListener('dragleave', function (e) {
  if (!e.relatedTarget) mainEl.classList.remove('dragover');
});
window.addEventListener('drop', function (e) {
  e.preventDefault();
  mainEl.classList.remove('dragover');
  filesFromDrop(e.dataTransfer).then(addFiles);
});

window.addEventListener('keydown', function (e) {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') {
    if (e.key === 'Escape') e.target.blur();
    return;
  }
  if (selA < 0) return;
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    var step = e.key === 'ArrowDown' ? 1 : -1;
    if (run) {
      // walk down the list like clicking each row
      var at = visible.indexOf(selB >= 0 ? selB : selA) + step;
      if (at >= 0 && at < visible.length) {
        if (!samples[visible[at]].run) selB = -1;
        choose(visible[at]);
      }
      return;
    }
    var pos = visible.indexOf(selA) + step;
    // skip over B so stepping through the list keeps the comparison
    if (visible[pos] === selB) pos += step;
    if (pos >= 0 && pos < visible.length) {
      var keepB = selB;
      setA(visible[pos]);
      if (keepB >= 0 && selB < 0) { selB = keepB; refresh(); }
    }
  } else if (e.key === ' ') {
    e.preventDefault();
    togglePlay('a');
  } else if (e.key === 'b' && selB >= 0) {
    togglePlay('b');
  } else if (e.key === 'd' && selB >= 0) {
    opts.bMode = opts.bMode === 'diff' ? 'spec' : 'diff';
    refresh();
  } else if (e.key === 'Escape') {
    if (view) { view = null; drawAll(); }
  }
});

var resizeTimer = null;
window.addEventListener('resize', function () {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(drawAll, 80);
});

loadRunsFolder();
