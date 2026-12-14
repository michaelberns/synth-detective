// viewer for the synth detective runs
// shows the sounds from runs/ (or any dropped folder of wav files),
// one sound (A) or two on top of each other (A and B)

var samples = [];   // { id, path, name, group, sr, data, dur, peak, rms }
var visible = [];   // indices into samples that pass the filter, in list order
var selA = -1;
var selB = -1;
var run = null;     // results.json from run.py, null if we only have plain wav files
var view = null;    // { t0, t1 } in seconds when zoomed in, null = whole sound
var opts = { win: 1024, scale: 'log', range: 80, bMode: 'spec' };  // bMode: 'spec' or 'over'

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
    pix: null, cols: 0, rows: 0, pw: 0, sh: 0, isOver: false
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
  samples.forEach(function (s) { if (!s.live) { s.tid = -1; s.run = null; s.order = 99999; } });
  if (!run) return;
  run.targets.forEach(function (t, ti) {
    t.runs.forEach(function (r) { r.main = mainLoss(t); });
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
    var res = await fetch(base + 'results.json', { cache: 'no-store' });   // it changes when a search is saved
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
      arrayBuffer: function () { return fetch(base + name, { cache: 'no-store' }).then(function (r) { return r.arrayBuffer(); }); }
    };
  });
  $('empty').firstElementChild.textContent = 'loading ' + files.length + ' sounds';
  await addFiles(files);
}

// p describes one setting (name, lo, hi, log, unit), x is its value on the 0..1 scale
function fmtValue(p, x) {
  var v = p.log ? p.lo * Math.pow(p.hi / p.lo, x) : p.lo + (p.hi - p.lo) * x;
  if (p.unit === 's') return (v * 1000).toFixed(0) + ' ms';
  if (p.unit === 'Hz') return v.toFixed(0) + ' Hz';
  if (p.unit === 'x') return v.toFixed(3);
  return v.toFixed(2);
}

function fmtParam(i, x) { return fmtValue(run.params[i], x); }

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

// the last four belong to the warm start: a parameter estimation network predicts the settings and
// the search is initialised there (compare_warm.py). cmaes is the same search from a cold start.
var METHOD_NAMES = { ga: 'genetic', grad: 'gradient', hybrid: 'genetic then gradient', grad_pitch: 'gradient, pitch start',
                     ga_cmaes: 'genetic then CMA-ES', cmaes: 'CMA-ES', estimate: 'network estimate',
                     warm_cmaes: 'CMA-ES, warm start', warm_grad: 'gradient, warm start',
                     // the matches of the six methods of the SpiegeLib paper, as audio from their data
                     paper_mlp: 'paper: MLP', paper_lstm: 'paper: LSTM', paper_bi_lstm: 'paper: LSTM++',
                     paper_cnn: 'paper: CNN', paper_ga: 'paper: genetic algorithm', paper_nsga: 'paper: NSGA-III',
                     // our searches on our second synth (SYNTH=fm, synth_fm.py)
                     fm_estimate: 'FM synth: network estimate', fm_cmaes: 'FM synth: CMA-ES',
                     fm_ga_cmaes: 'FM synth: genetic then CMA-ES', fm_warm_cmaes: 'FM synth: CMA-ES, warm start',
                     fm_grad: 'FM synth: gradient', fm_warm_grad: 'FM synth: gradient, warm start' };
var METHOD_SHORT = { ga: 'gen.', grad: 'grad.', hybrid: 'hybrid', grad_pitch: 'g.pitch', ga_cmaes: 'gen+cma',
                     cmaes: 'cma', estimate: 'estimate', warm_cmaes: 'cma, warm', warm_grad: 'grad, warm',
                     paper_mlp: 'p:mlp', paper_lstm: 'p:lstm', paper_bi_lstm: 'p:lstm++', paper_cnn: 'p:cnn',
                     paper_ga: 'p:ga', paper_nsga: 'p:nsga',
                     fm_estimate: 'fm estimate', fm_cmaes: 'fm cma', fm_ga_cmaes: 'fm gen+cma',
                     fm_warm_cmaes: 'fm cma, warm', fm_grad: 'fm grad.', fm_warm_grad: 'fm grad, warm' };
var METHOD_DASH = { ga: [], grad: [4, 3], hybrid: [9, 3], grad_pitch: [1, 3], ga_cmaes: [12, 3, 2, 3],
                    cmaes: [2, 2], estimate: [1, 6], warm_cmaes: [16, 2], warm_grad: [6, 2, 1, 2],
                    paper_mlp: [1, 4], paper_lstm: [1, 4], paper_bi_lstm: [1, 4], paper_cnn: [1, 4],
                    paper_ga: [1, 4], paper_nsga: [1, 4],
                    fm_estimate: [1, 6], fm_cmaes: [2, 2], fm_ga_cmaes: [12, 3, 2, 3], fm_warm_cmaes: [16, 2],
                    fm_grad: [4, 3], fm_warm_grad: [6, 2, 1, 2] };

// most searches get run.budget renders, a run can say that it got more
function budgetOf(r) {
  return r.budget || run.budget;
}

// every target has one main loss, the one its five standard searches used:
// plain multi scale for our own synth targets, the one with a floor for recordings
function mainLoss(t) {
  return t.main_loss || 'multiscale';
}

var LOSS_KEYS = ['multiscale', 'multiscale_floor', 'logmel', 'mfcc', 'waveform'];

// name of a similarity measure, to be followed by the word "loss".
// next to the loss with a floor, the usual multi scale loss is called plain.
function lossName(k, main) {
  if (k === 'multiscale') return main === 'multiscale_floor' ? 'plain' : 'multi scale';
  if (k === 'multiscale_floor') return 'floor';
  return { logmel: 'log mel', mfcc: 'MFCC', waveform: 'waveform' }[k] || k;
}

// the same as a label that stands on its own
function lossRow(k, main) {
  var n = lossName(k, main);
  return n === 'floor' || n === 'plain' ? n + ' loss' : n;
}

function runLabel(r) {
  var m = METHOD_NAMES[r.method];
  // the measure is only named when it is not the main one of this target
  var main = r.main || 'multiscale';
  var l = r.loss === main ? '' : ', ' + lossRow(r.loss, main);
  var b = budgetOf(r) !== run.budget ? ', ' + Math.round(budgetOf(r) / 1000) + 'k renders' : '';
  return (r.live ? 'live ' : r.rerun ? 'new ' : '') + m + l + b;
}

// short name of a search, for table heads and plot labels
function shortLabel(r) {
  var m = METHOD_SHORT[r.method] || r.method;
  var main = r.main || 'multiscale';
  return r.loss === main ? m : m + ', ' + lossName(r.loss, main);
}

// name of a target: the label from run.py, or its id for older result files
function targetName(t) {
  return t.label || t.id;
}

// the setting error of a search as text. empty when there are no true settings.
function errText(r, digits) {
  if (r.param_error === null || r.param_error === undefined || isNaN(r.param_error)) return '';
  return r.param_error.toFixed(digits);
}

// the name shown above a plot
function sampleLabel(s) {
  if (!run || s.tid < 0) return s.name;
  var name = targetName(run.targets[s.tid]);
  return s.run ? 'match for ' + name + ': ' + runLabel(s.run) : 'target: ' + name;
}

function addCaption(list, text, cls, right) {
  var g = document.createElement('div');
  g.className = 'group ' + (cls || '');
  g.textContent = text;
  if (right) {
    // names what the numbers at the right of the rows below are
    var u = document.createElement('span');
    u.className = 'unit';
    u.textContent = right;
    g.appendChild(u);
  }
  list.appendChild(g);
  return g;
}

function addRow(list, i, text, right, cls) {
  var row = document.createElement('div');
  row.className = 'item ' + cls + (i === selA ? ' isA' : '') + (i === selB ? ' isB' : '');
  row.title = samples[i].path;
  row.innerHTML = '<span class="mark"></span><span class="name"></span><span class="dur"></span>';
  row.children[0].textContent = i === selA ? 'A' : i === selB ? 'B' : (/trow/.test(cls) ? '\u25b8' : '');
  row.children[1].textContent = text;
  row.children[2].textContent = right;
  row.onclick = function (e) {
    if (e.shiftKey) setB(i); else choose(i);
  };
  // rows can be dragged onto plot A or B
  row.draggable = true;
  row.ondragstart = function (e) {
    e.dataTransfer.setData('text/plain', 'sample:' + i);
    $('dropB').hidden = selB >= 0;
  };
  row.ondragend = function () { $('dropB').hidden = true; };
  list.appendChild(row);
  visible.push(i);
}

function renderList() {
  var list = $('list');
  list.innerHTML = '';
  visible = [];
  $('filter').hidden = !!run;

  if (run) {
    // one row per sound. the sound that is open shows its matches under it, sorted into blocks.
    var open = selA >= 0 ? samples[selA].tid : -1;
    var lastKind = null;
    addCaption(list, '1. open a sound', 'step');
    run.targets.forEach(function (t, ti) {
      var k = -1;
      samples.forEach(function (s, j) { if (s.tid === ti && !s.run) k = j; });
      if (k < 0) return;
      // four groups: sounds from our own synth, recorded single notes, recorded
      // sounds that our synth is not made for, and the targets of the SpiegeLib paper (compare_paper.py)
      var kind = t.true ? 'synth' : (t.group || 'not_ideal');
      if (kind !== lastKind) {
        addCaption(list, {
          synth: 'made by our own synth, true settings known',
          suited: 'recorded single notes',
          not_ideal: 'recordings our synth can not make',
          paper: 'sounds of the SpiegeLib paper'
        }[kind], 'kind');
        lastKind = kind;
      }
      // the caption says that these are sounds of the paper, so the row does not repeat it
      var name = kind === 'paper' ? targetName(t).replace(/ \(Dexed[^)]*\)$/, '') : targetName(t);
      addRow(list, k, name, t.true ? fmtParam(0, t.true[0]) : (t.note_hz ? t.note_hz.toFixed(0) + ' Hz' : ''), 'trow');
      if (ti !== open) return;
      // right column: setting error where the true settings are known, else the loss
      addCaption(list, '2. pick a match', 'step sub', t.true ? 'setting error' : 'loss');
      var rows = [];
      samples.forEach(function (s, j) { if (s.tid === ti && s.run) rows.push(j); });
      var value = function (j) {
        if (t.true) return errText(samples[j].run, 2);
        var v = samples[j].run.scores ? samples[j].run.scores[mainLoss(t)] : undefined;
        return v === undefined ? '' : v.toPrecision(3);
      };
      var addBlocks = function (js) {
        BLOCKS.forEach(function (bl) {
          var mine = js.filter(function (j) { return blockOf(samples[j].run) === bl[0]; });
          if (!mine.length) return;
          mine.sort(function (x, y) { return blockRank(samples[x].run) - blockRank(samples[y].run) || x - y; });
          if (bl[1]) addCaption(list, bl[1], 'block');
          mine.forEach(function (j) { addRow(list, j, rowLabel(samples[j].run), value(j), 'sub'); });
        });
      };
      if (kind !== 'paper') { addBlocks(rows); return; }
      // a sound of the paper: what the paper published, then our FM synth, then our own synth.
      // the last part is folded, our own synth can not make these sounds
      var where = function (j) { var r = samples[j].run; return /^paper_/.test(r.method) ? 'pub' : (r.synth ? 'fm' : 'own'); };
      [['pub', 'published by the paper, made on Dexed'], ['fm', 'on our FM synth, built like theirs'],
       ['own', 'on our own synth, which can not make FM sounds']].forEach(function (w) {
        var js = rows.filter(function (j) { return where(j) === w[0]; });
        if (!js.length) return;
        var fold = w[0] === 'own';
        var shut = fold && !showOwn && js.indexOf(selB) < 0;
        var cap = addCaption(list, (fold ? (shut ? '\u25b8 ' : '\u25be ') : '') + w[1] + (shut ? ' (' + js.length + ')' : ''), 'where' + (fold ? ' fold' : ''));
        if (fold) cap.onclick = function () { showOwn = !showOwn; renderList(); };
        if (!shut) addBlocks(js);
      });
    });
    var other = false;
    samples.forEach(function (s, j) {
      if (s.tid >= 0) return;
      if (!other) addCaption(list, 'other files');
      other = true;
      addRow(list, j, s.name, fmtDur(s.dur), '');
    });
  } else {
    var q = $('filter').value.toLowerCase();
    var groups = {};
    samples.forEach(function (s) { groups[s.group] = 1; });
    var showGroups = Object.keys(groups).length > 1;
    var last = null;
    samples.forEach(function (s, i) {
      if (q && s.path.toLowerCase().indexOf(q) < 0) return;
      if (showGroups && s.group !== last) {
        addCaption(list, s.group || '.');
        last = s.group;
      }
      addRow(list, i, s.name, fmtDur(s.dur), '');
    });
  }

  var cur = list.querySelector('.isB') || list.querySelector('.isA');
  if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: 'nearest' });
}

// a plain click. a match is always shown under its own target.
function choose(i) {
  var s = samples[i];
  if (!run) { setA(i); return; }
  var newA = i, newB = -1;
  if (s.run) {
    samples.forEach(function (x, k) { if (x.tid === s.tid && !x.run) { newA = k; newB = i; } });
  }
  stop();
  if (newA !== selA) view = null;
  selA = newA;
  selB = newB;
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

  panels.a.el.querySelector('.pname').textContent = sampleLabel(samples[selA]);
  panels.a.el.querySelector('.pstats').textContent = statsText(samples[selA]);
  if (selB >= 0) {
    panels.b.el.querySelector('.pname').textContent = sampleLabel(samples[selB]);
    panels.b.el.querySelector('.pstats').textContent = statsText(samples[selB]);
  }
  $('modeSpec').className = opts.bMode === 'spec' ? 'on' : '';
  $('modeOver').className = opts.bMode === 'over' ? 'on' : '';
  $('legend').hidden = opts.bMode !== 'over' || selB < 0;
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
  renderLiveButtons();
  var t = run.targets[a.tid];
  var b = selB >= 0 ? samples[selB].run : null;

  // a match made with our second synth (synth_fm.py) has other settings than our own synth.
  // it gets the rows of its synth, and only matches of that synth stand next to it.
  var other = b && b.synth && run.synths && run.synths[b.synth] ? b.synth : null;
  var rows = other ? run.synths[other].params : run.params;
  // columns: genetic and gradient as the reference, plus whatever is selected as B
  var cols = other ? [] : t.runs.filter(function (r) { return r.name === 'ga' || r.name === 'grad'; });
  // a warm started search began at the network estimate, so the estimate stands next to it
  var estName = (other ? other + '_' : '') + 'estimate';
  var estRun = t.runs.filter(function (r) { return r.name === estName; })[0];
  var warm = !!(b && /(^|_)warm_/.test(b.method) && estRun);
  if (warm) cols.push(estRun);
  if (b && cols.indexOf(b) < 0) cols.push(b);

  // second column: the true settings. a recorded note only has its pitch, other recordings have nothing.
  var ref = other ? '' : (t.true ? 'true' : (t.note_hz ? 'note' : ''));
  var h = '';
  if (t.limit) {
    // what our synth can not do with this recording, and what could be done about it (from run.py)
    h += '<div class="limit"><b>' + (t.group === 'suited' ? 'still off' : 'why it fails') + '</b> ' + t.limit +
         '<br><b>could help</b> ' + t.potential + '</div>';
  }
  if (other === 'fm') {
    h += '<p>This match was made with our second synth, a two operator FM synth built like the Dexed set up of ' +
         'the paper (synth_fm.py). Its settings are below. The carrier is fixed at the note.</p>';
  }
  if (warm) {
    h += '<p>Warm start. A parameter estimation network predicted the settings from the target audio, and this ' +
         'search was initialised at that estimate. The estimate is the column before this one. To see and hear ' +
         'it, click it in the list on the left.</p>';
  }
  h += '<table><tr><th></th>' + (ref ? '<th>' + ref + '</th>' : '');
  cols.forEach(function (r) {
    h += '<th' + (r === b ? ' class="sel"' : '') + '>' + (r.live ? 'live' : (r.rerun ? 'new ' : '') + shortLabel(r)) + '</th>';
  });
  h += '</tr>';
  rows.forEach(function (p, i) {
    h += '<tr><td>' + p.name.replace('_', ' ') + '</td>';
    if (ref === 'true') h += '<td>' + fmtParam(i, t.true[i]) + '</td>';
    else if (ref) h += '<td>' + (i === 0 ? t.note_hz.toFixed(0) + ' Hz' : '') + '</td>';
    cols.forEach(function (r) {
      // settings only where they belong to these rows: a match from the paper has none of ours,
      // and a match of the second synth has no place in the rows of our own synth
      var mine = r.params && (r.synth || null) === other;
      var off = mine && !other && t.true && Math.abs(r.params[i] - t.true[i]) > 0.15;
      h += '<td' + (off ? ' class="off"' : '') + '>' + (mine ? fmtValue(p, r.params[i]) : '') + '</td>';
    });
    h += '</tr>';
  });
  var blank = ref ? '<td></td>' : '';
  if (t.true) {
    h += '<tr class="gap"><td>setting error</td>' + blank;
    cols.forEach(function (r) { h += '<td>' + errText(r, 3) + '</td>'; });
    h += '</tr>';
  }
  if (t.note_hz) {
    // how close the match is to the note, measured on the audio (evaluate.py)
    var card = function (name, cls, text) {
      h += '<tr' + cls + '><td>' + name + '</td>' + blank;
      cols.forEach(function (r) { h += r.card ? text(r.card) : '<td></td>'; });
      h += '</tr>';
    };
    card('pitch off', ' class="gap"', function (c) {
      var v = Math.round(c.pitch_cents);
      return '<td' + (Math.abs(v) > 50 ? ' class="off"' : '') + '>' + (v > 0 ? '+' : '') + v + ' c</td>';
    });
    card('harmonics off', '', function (c) {
      return '<td' + (c.harmonics_db > 10 ? ' class="off"' : '') + '>' + c.harmonics_db.toFixed(1) + ' dB</td>';
    });
    card('loudness off', '', function (c) { return '<td>' + c.loudness_db.toFixed(1) + ' dB</td>'; });
  }
  // the similarity measures, the main one of this target first
  var main = mainLoss(t);
  var first = true;
  [main].concat(LOSS_KEYS.filter(function (k) { return k !== main; })).forEach(function (k) {
    if (!cols.some(function (r) { return r.scores && r.scores[k] !== undefined; })) return;
    h += '<tr' + (first && !t.true ? ' class="gap"' : '') + '><td>' + lossRow(k, main) + '</td>' + blank;
    first = false;
    cols.forEach(function (r) { h += '<td>' + (r.scores && r.scores[k] !== undefined ? r.scores[k].toPrecision(3) : '') + '</td>'; });
    h += '</tr>';
  });
  h += '</table>';
  if (t.true) {
    h += '<p>True settings next to what each search found. Red = more than 0.15 off on the 0 to 1 scale. ' +
         'Lower rows: distance between match and target.</p>';
  } else if (t.note_hz) {
    h += '<p>A recording has no true settings. Pitch off is measured on the audio, in cents (under 10 is in tune). ' +
         'Harmonics off and loudness off are average gaps in dB, about 3 is small. ' +
         'Red: another note, or harmonics more than 10 dB off. ' +
         'Floor loss is the loss the searches use on recordings (<a href="theory.html#floor">why</a>).</p>';
  } else {
    h += '<p>A recording has no true settings. Lower rows: distance between match and target. ' +
         'Floor loss is the loss the searches use on recordings (<a href="theory.html#floor">why</a>).</p>';
  }

  if (t.reference) {
    // two points to read the loss against
    h += '<p>For scale: silence gets a ' + lossRow(main, main) + (lossRow(main, main).indexOf('loss') < 0 ? ' loss' : '') + ' of ' +
         t.reference.silence.toPrecision(3) + ' on this target, random settings ' + t.reference.random.toPrecision(3) +
         ' (median of 64).</p>';
  }

  // loss curves. the small plot shows a few searches only: the first two as a reference, CMA-ES
  // from a cold start, our final method, and the match that is picked. the big plot (pop out) has all.
  // a live run on another measure has its own scale, so it is drawn alone.
  var pre = other ? other + '_' : '';
  var byName = function (n) {
    return t.runs.filter(function (r) { return r.name === pre + n && r.loss === main && !r.rerun; })[0];
  };
  var curves = [byName('ga'), byName('grad'), byName('cmaes'), byName('warm_cmaes_restarts') || byName('warm_cmaes')]
    .filter(function (r) { return r && r.history && r.history.length; });
  if (b && b.loss === main && b.history && b.history.length && curves.indexOf(b) < 0) curves.push(b);
  var what = lossName(main, main);
  if (b && b.loss !== main) { curves = [b]; what = lossName(b.loss, main); }
  $('curveName').textContent = 'best ' + what + ' loss so far, against renders';
  // the big version of this plot shows every search on this measure, also the long one
  bigRuns = t.runs.filter(function (r) { return r.loss === main; });
  if (b && b.loss === main && bigRuns.indexOf(b) < 0) bigRuns.push(b);
  if (b && b.loss !== main) bigRuns = [b];
  bigWhat = what;
  bigTarget = targetName(t);
  $('sliceB').hidden = selB < 0;
  $('infoBody').innerHTML = h;
  $('popOpen').onclick = function (e) { e.preventDefault(); openPop(); };
  $('popOpen2').onclick = function (e) { e.preventDefault(); openCurve(); };
  $('curve').onclick = openCurve;
  if (!$('pop2').hidden) drawBigCurve(true);
  $('slice').onclick = openPop;
  drawCurve(curves, b);
  drawSlice();
}

function fitCanvas(cv) {
  var dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(cv.clientWidth * dpr);
  cv.height = Math.round(cv.clientHeight * dpr);
  var g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.font = '10px Menlo, Consolas, monospace';
  g.lineWidth = 1;
  return g;
}

function drawCurve(runs, sel) {
  var cv = $('curve');
  var g = fitCanvas(cv);
  var w = cv.clientWidth, h = cv.clientHeight;
  var key = $('curveKey');
  key.innerHTML = '';

  var lo = 1e9, hi = -1e9;
  runs.forEach(function (r) {
    r.history.forEach(function (pt) {
      lo = Math.min(lo, Math.log10(pt[1]));
      hi = Math.max(hi, Math.log10(pt[1]));
    });
  });
  if (lo > hi) return; // nothing to draw yet
  if (hi - lo < 0.05) hi = lo + 0.05;
  var most = 0;
  runs.forEach(function (r) { most = Math.max(most, budgetOf(r)); });
  var L = 40, R = 8, T = 8, B = 18;
  var xOf = function (n) { return L + n / most * (w - L - R); };
  var yOf = function (v) { return T + (hi - Math.log10(v)) / (hi - lo) * (h - T - B); };

  g.fillStyle = '#8c8c8c';
  g.strokeStyle = '#444';
  g.strokeRect(L + 0.5, T + 0.5, w - L - R, h - T - B);
  g.textBaseline = 'middle';
  g.textAlign = 'right';
  // a line and a number at every power of ten. when there is none inside, the two ends
  var ticks = [];
  for (var p = Math.ceil(lo); p <= Math.floor(hi); p++) ticks.push(p);
  if (ticks.length) {
    ticks.forEach(function (p) {
      var y = Math.round(yOf(Math.pow(10, p))) + 0.5;
      g.strokeStyle = '#2a2a2a';
      g.beginPath();
      g.moveTo(L + 1, y);
      g.lineTo(w - R, y);
      g.stroke();
      g.fillText(p >= 0 ? String(Math.pow(10, p)) : Math.pow(10, p).toFixed(-p), L - 5, y);
    });
  } else {
    g.fillText(Math.pow(10, hi).toPrecision(2), L - 5, T + 4);
    g.fillText(Math.pow(10, lo).toPrecision(2), L - 5, h - B - 2);
  }
  g.textBaseline = 'top';
  g.textAlign = 'left';
  g.fillText('0', L, h - B + 5);
  g.textAlign = 'right';
  g.fillText(most + ' renders', w - R, h - B + 5);

  // the match that is picked is drawn last and thicker. every line is named under the plot
  var line = function (r, on) {
    g.strokeStyle = curveColor(r);
    g.lineWidth = on ? 2.5 : 1.2;
    g.beginPath();
    r.history.forEach(function (pt, i) {
      if (i === 0) g.moveTo(xOf(pt[0]), yOf(pt[1])); else g.lineTo(xOf(pt[0]), yOf(pt[1]));
    });
    g.stroke();
  };
  runs.forEach(function (r) {
    if (!r.history.length) return;
    if (r !== sel) line(r, false);
    var k = document.createElement('span');
    if (r === sel) k.className = 'sel';
    var sw = document.createElement('i');
    sw.style.background = curveColor(r);
    k.appendChild(sw);
    k.appendChild(document.createTextNode(rowLabel(r)));
    key.appendChild(k);
  });
  if (sel && runs.indexOf(sel) >= 0 && sel.history.length) line(sel, true);
  g.lineWidth = 1;
}

// ---------- the loss plot as a big floating window ----------

var bigRuns = [];        // the searches that can be shown, set in renderInfo
var bigWhat = '';
var bigTarget = '';
var hiddenCurves = {};   // searches that are switched off in the list, by name
var curveMouse = null;
var CURVE_COLORS = { ga: '#e4e4e4', grad: '#f87171', hybrid: '#5fd38d', grad_pitch: '#e8d44d', ga_cmaes: '#a78bfa',
                     cmaes: '#60a5fa', estimate: '#9ca3af', warm_cmaes: '#fb923c', warm_grad: '#f472b6',
                     paper_mlp: '#6b7280', paper_lstm: '#6b7280', paper_bi_lstm: '#6b7280', paper_cnn: '#6b7280',
                     paper_ga: '#34d399', paper_nsga: '#22d3ee',
                     fm_estimate: '#9ca3af', fm_cmaes: '#60a5fa', fm_ga_cmaes: '#a78bfa', fm_warm_cmaes: '#fb923c',
                     fm_grad: '#f87171', fm_warm_grad: '#f472b6' };

// the six methods of the paper, rebuilt from their source and run on our synths
// (paper_nets.py and paper_search.py). not the same as paper_*: those are their own audio from Dexed
[['mlp', 'MLP'], ['lstm', 'LSTM'], ['bi_lstm', 'LSTM++'], ['cnn', 'CNN'],
 ['ga', 'genetic algorithm'], ['nsga', 'NSGA-III']].forEach(function (m, k) {
  ['', 'fm_'].forEach(function (pre) {
    var key = pre + 'their_' + m[0];
    METHOD_NAMES[key] = (pre ? 'FM synth: ' : '') + 'paper method rebuilt: ' + m[1];
    METHOD_SHORT[key] = (pre ? 'fm ' : '') + 'r:' + m[0].replace('bi_lstm', 'lstm++');
    METHOD_DASH[key] = k < 4 ? [1, 6] : [5, 2, 1, 2];
    CURVE_COLORS[key] = k < 4 ? '#6b7280' : (k === 4 ? '#34d399' : '#22d3ee');
  });
});

// combinations of their parts and ours (the last block of paper_search.py)
[['cmaes_mfcc', 'CMA-ES with MFCC objective', 'cma mfcc', [2, 2], '#fde047'],
 ['warm_cmaes_mfcc', 'CMA-ES with MFCC objective, warm start', 'cma mfcc, warm', [16, 2], '#fde047'],
 ['cmaes_two_stage', 'CMA-ES, MFCC objective then our loss', 'cma 2 stage', [2, 2], '#c084fc'],
 ['warm_cmaes_two_stage', 'CMA-ES, MFCC objective then our loss, warm start', 'cma 2 stage, warm', [16, 2], '#c084fc'],
 ['warm_nsga', 'NSGA-III, warm start', 'nsga, warm', [5, 2, 1, 2], '#f0abfc'],
 ['warm_cmaes_restarts', 'CMA-ES, warm start, with restarts', 'cma warm, restarts', [], '#4ade80']].forEach(function (m) {
  ['', 'fm_'].forEach(function (pre) {
    METHOD_NAMES[pre + m[0]] = (pre ? 'FM synth: ' : '') + m[1];
    METHOD_SHORT[pre + m[0]] = (pre ? 'fm ' : '') + m[2];
    METHOD_DASH[pre + m[0]] = m[3];
    CURVE_COLORS[pre + m[0]] = m[4];
  });
});

// ---------- the list: short names and blocks ----------

// short names for the rows of the list. the heading above a block says where a match
// comes from, so the rows do not repeat it.
var ROW_NAMES = { cmaes: 'CMA-ES, cold start', estimate: 'network estimate, no search',
                  warm_cmaes_restarts: 'CMA-ES, warm start, restarts',
                  cmaes_mfcc: 'CMA-ES, MFCC objective', warm_cmaes_mfcc: 'CMA-ES, MFCC objective, warm start',
                  cmaes_two_stage: 'MFCC objective, then our loss, cold start',
                  warm_cmaes_two_stage: 'MFCC objective, then our loss',
                  their_mlp: 'MLP', their_lstm: 'LSTM', their_bi_lstm: 'LSTM++', their_cnn: 'CNN',
                  their_ga: 'genetic algorithm', their_nsga: 'NSGA-III',
                  paper_mlp: 'MLP', paper_lstm: 'LSTM', paper_bi_lstm: 'LSTM++', paper_cnn: 'CNN',
                  paper_ga: 'genetic algorithm', paper_nsga: 'NSGA-III' };

function rowLabel(r) {
  var m = r.method.replace(/^fm_/, '');
  var name = ROW_NAMES[m] || METHOD_NAMES[m] || METHOD_NAMES[r.method] || r.method;
  var main = r.main || 'multiscale';
  var l = r.loss === main ? '' : ', ' + lossRow(r.loss, main);
  var b = budgetOf(r) !== run.budget ? ', ' + Math.round(budgetOf(r) / 1000) + 'k renders' : '';
  return (r.live ? 'live ' : r.rerun ? 'new ' : '') + name + l + b;
}

// the blocks the matches of a sound are sorted into, in this order
var BLOCKS = [['published', ''], ['final', 'our final method'], ['steps', 'steps on the way'], ['first', 'first searches'],
              ['other', 'other measures and experiments'], ['rebuilt', 'methods of the paper, rebuilt']];
var BLOCK_ORDER = { final: ['warm_cmaes_restarts', 'warm_cmaes'], steps: ['cmaes', 'ga_cmaes', 'estimate', 'warm_grad'],
                    first: ['ga', 'grad', 'hybrid', 'grad_pitch'],
                    rebuilt: ['their_nsga', 'their_ga', 'their_mlp', 'their_lstm', 'their_bi_lstm', 'their_cnn'],
                    published: ['paper_nsga', 'paper_ga', 'paper_mlp', 'paper_lstm', 'paper_bi_lstm', 'paper_cnn'] };
var showOwn = false;     // a sound of the paper: are the matches of our own synth unfolded

function blockOf(r) {
  var m = r.method.replace(/^fm_/, '');
  if (/^paper_/.test(m)) return 'published';
  if (/^their_/.test(m)) return 'rebuilt';
  // a search that followed another measure than the main one of this sound
  if (r.loss !== (r.main || 'multiscale')) return 'other';
  for (var k in BLOCK_ORDER) if (BLOCK_ORDER[k].indexOf(m) >= 0) return k;
  return 'other';   // the mixes of their parts and ours
}

// place of a match inside its block: the order above, then the order of the result file.
// new and live runs come last
function blockRank(r) {
  var o = BLOCK_ORDER[blockOf(r)];
  var k = o ? o.indexOf(r.method.replace(/^fm_/, '')) : -1;
  return (r.live || r.rerun ? 100 : 0) + (k < 0 ? 50 : k);
}

function curveKey(r) { return r.live ? 'live' : r.name; }
function curveColor(r) { return r.live ? '#2dd4bf' : (CURVE_COLORS[r.method] || '#e4e4e4'); }

function openCurve() {
  var el = $('pop2');
  if (el.hidden) {
    el.hidden = false;
    var w = Math.min(1040, window.innerWidth - 40), h = Math.min(640, window.innerHeight - 80);
    el.style.width = w + 'px';
    el.style.height = h + 'px';
    el.style.left = Math.max(10, (window.innerWidth - w) / 2) + 'px';
    el.style.top = Math.max(50, (window.innerHeight - h) / 2) + 'px';
  }
  drawBigCurve(true);
}

// loss of a search after n renders (the last recorded point at or before n).
// null before its first point and after it has stopped.
function lossAt(r, n) {
  if (n > r.history[r.history.length - 1][0]) return null;   // this search had already stopped
  var val = null;
  for (var i = 0; i < r.history.length; i++) {
    if (r.history[i][0] > n) break;
    val = r.history[i][1];
  }
  return val;
}

function drawBigCurve(rebuildList) {
  if ($('pop2').hidden || !run) return;
  $('curveTitle').textContent = bigTarget + ': best ' + bigWhat + ' loss during each search';

  // the list on the right, one tick box and one play button per search
  if (rebuildList) {
    $('curveRun').textContent = 'run the ticked searches again on this target';
    var list = $('curveLegend');
    list.innerHTML = '';
    var tRow = document.createElement('div');
    tRow.className = 'trow';
    tRow.appendChild(listenButton(function () { return samples[selA]; }));
    tRow.appendChild(document.createTextNode('target: ' + bigTarget));
    list.appendChild(tRow);
    bigRuns.forEach(function (r) {
      var row = document.createElement('label');
      var box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = !hiddenCurves[curveKey(r)];
      box.onchange = function () { hiddenCurves[curveKey(r)] = !box.checked; drawBigCurve(false); };
      var sw = document.createElement('i');
      sw.style.background = curveColor(r);
      var name = document.createElement('span');
      var end = r.history.length ? r.history[r.history.length - 1] : null;
      name.textContent = runLabel(r);
      var info = document.createElement('small');
      info.textContent = end ? 'ends at ' + end[1].toPrecision(3) + ' after ' + end[0] + ' renders' : 'no data yet';
      name.appendChild(info);
      row.appendChild(box);
      row.appendChild(sw);
      row.appendChild(name);
      row.appendChild(listenButton(function () {
        for (var k = 0; k < samples.length; k++) if (samples[k].run === r) return samples[k];
        return null;
      }));
      list.appendChild(row);
    });
  }

  var cv = $('curveBig');
  var g = fitCanvas(cv);
  var w = cv.clientWidth, h = cv.clientHeight;
  var L = 70, R = 18, T = 14, B = 46;
  var pw = w - L - R, ph = h - T - B;
  if (pw < 40 || ph < 40) return;
  g.font = '11px Menlo, Consolas, monospace';

  var shown = bigRuns.filter(function (r) { return !hiddenCurves[curveKey(r)] && r.history.length; });
  // the first 2000 renders are where most searches do most of their work
  var most = 2000;
  if (!$('curveZoom').checked) shown.forEach(function (r) { most = Math.max(most, budgetOf(r)); });
  var lo = 1e9, hi = -1e9;
  shown.forEach(function (r) {
    r.history.forEach(function (pt) {
      if (pt[0] > most) return;
      lo = Math.min(lo, Math.log10(pt[1]));
      hi = Math.max(hi, Math.log10(pt[1]));
    });
  });
  if (lo > hi) { lo = 0; hi = 1; }
  if (hi - lo < 0.1) { hi += 0.05; lo -= 0.05; }
  var pad = (hi - lo) * 0.04;
  lo -= pad; hi += pad;
  var xOf = function (n) { return L + n / most * pw; };
  var yOf = function (v) { return T + (hi - Math.log10(v)) / (hi - lo) * ph; };

  // loss axis: grid lines at 1, 2, 5 times a power of ten
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (var e = Math.floor(lo); e <= Math.ceil(hi); e++) {
    [1, 2, 5].forEach(function (m) {
      var v = m * Math.pow(10, e);
      if (Math.log10(v) < lo || Math.log10(v) > hi) return;
      g.strokeStyle = '#2a2a2a';
      g.beginPath(); g.moveTo(L, Math.round(yOf(v)) + 0.5); g.lineTo(L + pw, Math.round(yOf(v)) + 0.5); g.stroke();
      g.fillStyle = '#8c8c8c';
      g.fillText(String(+v.toPrecision(2)), L - 8, yOf(v));
    });
  }
  // render axis
  g.textAlign = 'center';
  g.textBaseline = 'top';
  var step = niceStep(most, Math.max(4, pw / 110));
  for (var n = 0; n <= most + 1; n += step) {
    g.strokeStyle = '#2a2a2a';
    g.beginPath(); g.moveTo(Math.round(xOf(n)) + 0.5, T); g.lineTo(Math.round(xOf(n)) + 0.5, T + ph); g.stroke();
    g.fillStyle = '#8c8c8c';
    g.fillText(String(n), xOf(n), T + ph + 7);
  }
  g.strokeStyle = '#555';
  g.strokeRect(L + 0.5, T + 0.5, pw, ph);
  // axis titles
  g.fillStyle = '#e4e4e4';
  g.fillText('number of synth renders used', L + pw / 2, T + ph + 26);
  g.save();
  g.translate(14, T + ph / 2);
  g.rotate(-Math.PI / 2);
  g.textBaseline = 'middle';
  g.fillText(bigWhat + ' loss, best so far (log scale, lower is better)', 0, 0);
  g.restore();

  // the lines
  g.save();
  g.beginPath(); g.rect(L, T, pw, ph); g.clip();
  shown.forEach(function (r) {
    g.strokeStyle = curveColor(r);
    g.lineWidth = r.live ? 2.5 : 1.75;
    g.setLineDash(r.rerun ? [7, 4] : []);   // new runs from the page are dashed
    g.beginPath();
    r.history.forEach(function (pt, i) {
      if (i === 0) g.moveTo(xOf(pt[0]), yOf(pt[1])); else g.lineTo(xOf(pt[0]), yOf(pt[1]));
    });
    g.stroke();
    if (r.history.length === 1) {
      // only the end result is known for this one, show it as a dot
      g.setLineDash([]);
      g.fillStyle = curveColor(r);
      g.beginPath(); g.arc(xOf(r.history[0][0]) - 4, yOf(r.history[0][1]), 4, 0, 2 * Math.PI); g.fill();
    }
  });
  g.restore();
  g.setLineDash([]);
  g.lineWidth = 1;

  // mouse: read off every shown search at that number of renders
  var read = 'move the mouse over the plot to read values';
  if (curveMouse !== null && curveMouse >= L && curveMouse <= L + pw) {
    var at = Math.round((curveMouse - L) / pw * most);
    g.strokeStyle = 'rgba(255,255,255,0.6)';
    g.beginPath(); g.moveTo(Math.round(curveMouse) + 0.5, T); g.lineTo(Math.round(curveMouse) + 0.5, T + ph); g.stroke();
    read = 'after ' + at + ' renders:';
    shown.forEach(function (r) {
      var v = lossAt(r, at);
      if (v === null) return;
      g.fillStyle = curveColor(r);
      g.beginPath(); g.arc(curveMouse, yOf(v), 3.5, 0, 2 * Math.PI); g.fill();
      read += '   ' + (r.live ? 'live' : (r.rerun ? 'new ' : '') + shortLabel(r)) + ' ' + v.toPrecision(3);
    });
  }
  $('curveRead').textContent = read;
}

// small play button for the list. find() gives the sample to play.
function listenButton(find) {
  var btn = document.createElement('button');
  btn.textContent = 'play';
  btn.className = 'listen';
  btn.onclick = function (e) {
    e.preventDefault();
    e.stopPropagation();
    var s = find();
    if (s) playWhole(s);
  };
  return btn;
}

// run the searches that are ticked in the list again on this target,
// with the number of renders from the select
$('curveRun').onclick = function () {
  var seen = {};
  liveQueue = [];
  bigRuns.forEach(function (r) {
    var key = r.method + '|' + r.loss;
    if (r.live || hiddenCurves[curveKey(r)] || seen[key]) return;
    seen[key] = 1;
    liveQueue.push({ method: r.method, loss: r.loss });
  });
  if (!liveQueue.length) { $('curveStat').textContent = 'tick at least one search'; return; }
  liveTotal = liveQueue.length;
  var first = liveQueue.shift();
  startLive(first.method, first.loss);
};
$('curveStop').onclick = function () { $('liveStop').onclick(); };
$('curveBudget').onchange = function () { $('liveBudget').value = this.value; };
$('liveBudget').onchange = function () { $('curveBudget').value = this.value; };

$('pop2Close').onclick = function () { $('pop2').hidden = true; };
$('curveZoom').onchange = function () { drawBigCurve(false); };
$('curveAll').onclick = function () { hiddenCurves = {}; drawBigCurve(true); };
$('curveNone').onclick = function () {
  bigRuns.forEach(function (r) { hiddenCurves[curveKey(r)] = true; });
  drawBigCurve(true);
};
$('curveBig').addEventListener('mousemove', function (e) {
  curveMouse = e.clientX - $('curveBig').getBoundingClientRect().left;
  drawBigCurve(false);
});
$('curveBig').addEventListener('mouseleave', function () { curveMouse = null; drawBigCurve(false); });
new ResizeObserver(function () { drawBigCurve(false); }).observe($('pop2'));


// level against frequency at the cursor time, A and B as two lines.
// this is one column of the spectrograms. drawn small in the side panel and,
// when it is popped out, big in the floating window.
var lastT = null;      // last cursor time, kept when the mouse leaves the plots
var popMouse = null;   // mouse x inside the big plot, in css pixels

function drawSlice() {
  if (selA < 0 || !panels.a.cols) return;
  if ($('slice') && !$('info').hidden) drawSliceOn($('slice'), false);
  if (!$('pop').hidden) drawSliceOn($('popCanvas'), true);
}

function sliceTime() {
  var v = curView();
  if (hover) return hover.t;
  if (lastT !== null && lastT >= v.t0 && lastT <= v.t1) return lastT;
  return (v.t0 + v.t1) / 2;
}

function drawSliceOn(cv, big) {
  var p = panels.a;
  var g = fitCanvas(cv);
  var w = cv.clientWidth, h = cv.clientHeight;
  var L = big ? 46 : 34, R = big ? 14 : 8, T = big ? 12 : 6, B = big ? 26 : 18;
  var pw = w - L - R, ph = h - T - B;
  if (pw < 20 || ph < 20) return;
  var v = curView();
  var t = sliceTime();
  var c = Math.min(p.cols - 1, Math.max(0, Math.floor((t - v.t0) / (v.t1 - v.t0) * p.cols)));
  var yOf = function (db) { return T + (-clampDb(db)) / opts.range * ph; };

  if (big) g.font = '11px Menlo, Consolas, monospace';
  g.fillStyle = '#8c8c8c';
  g.textBaseline = 'middle';
  g.textAlign = 'right';
  if (big) {
    // a grid line every 20 dB
    for (var db = 0; db >= -opts.range; db -= 20) {
      g.strokeStyle = '#2a2a2a';
      g.beginPath(); g.moveTo(L, Math.round(yOf(db)) + 0.5); g.lineTo(L + pw, Math.round(yOf(db)) + 0.5); g.stroke();
      g.fillText(db + ' dB', L - 6, yOf(db));
    }
  } else {
    g.fillText('0 dB', L - 4, T + 4);
    g.fillText('-' + opts.range, L - 4, h - B - 2);
  }
  g.textBaseline = 'top';
  g.textAlign = 'center';
  var ticks = big ? [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000] : [100, 1000, 5000];
  if (big && opts.scale !== 'log') {
    ticks = [];
    var fs = niceStep(freqRange().hi, 8);
    for (var f0 = 0; f0 <= freqRange().hi; f0 += fs) ticks.push(f0);
  }
  ticks.forEach(function (f) {
    var fr = fracOf(f);
    if (fr < 0 || fr > 1) return;
    var x = L + fr * pw;
    if (big) {
      g.strokeStyle = '#2a2a2a';
      g.beginPath(); g.moveTo(Math.round(x) + 0.5, T); g.lineTo(Math.round(x) + 0.5, T + ph); g.stroke();
    }
    if (big || (fr > 0.02 && fr < 0.98)) g.fillText(fmtHz(f) + (big ? ' Hz' : ''), x, h - B + 6);
  });
  g.strokeStyle = '#444';
  g.strokeRect(L + 0.5, T + 0.5, pw, ph);
  g.textAlign = 'right';
  g.fillText('t ' + t.toFixed(3) + ' s', w - R - 6, T + 6);

  function line(s, color) {
    var pix = spectroPixels(s, p.cols, p.rows);
    g.strokeStyle = color;
    g.lineWidth = big ? 1.5 : 1;
    g.beginPath();
    for (var r = p.rows - 1; r >= 0; r--) {
      var x = L + (1 - (r + 0.5) / p.rows) * pw;
      if (r === p.rows - 1) g.moveTo(x, yOf(pix[r * p.cols + c])); else g.lineTo(x, yOf(pix[r * p.cols + c]));
    }
    g.stroke();
    g.lineWidth = 1;
    return pix;
  }
  var pa = line(samples[selA], COL_A_CSS);
  var pb = selB >= 0 ? line(samples[selB], COL_B_CSS) : null;

  // in the big plot the mouse reads off frequency and both levels
  if (big && popMouse !== null && popMouse >= L && popMouse <= L + pw) {
    var frac = (popMouse - L) / pw;
    var row = Math.min(p.rows - 1, Math.max(0, Math.floor((1 - frac) * p.rows)));
    var f = freqAt(frac);
    var da = clampDb(pa[row * p.cols + c]);
    g.strokeStyle = 'rgba(255,255,255,0.6)';
    g.beginPath(); g.moveTo(Math.round(popMouse) + 0.5, T); g.lineTo(Math.round(popMouse) + 0.5, T + ph); g.stroke();
    var txt = f.toFixed(f < 1000 ? 1 : 0) + ' Hz  (' + noteName(f) + ')    A ' + da.toFixed(1) + ' dB';
    if (pb) {
      var dbb = clampDb(pb[row * p.cols + c]);
      txt += '    B ' + dbb.toFixed(1) + ' dB    A - B ' + (da - dbb >= 0 ? '+' : '') + (da - dbb).toFixed(1) + ' dB';
    }
    $('popRead').textContent = txt;
  } else if (big) {
    $('popRead').textContent = 'move the mouse over the plot to read values';
  }
}

// the floating window: open, close, drag by its bar, resize at its corner
function openPop() {
  var el = $('pop');
  if (el.hidden) {
    el.hidden = false;
    var w = Math.min(820, window.innerWidth - 40), h = Math.min(460, window.innerHeight - 80);
    el.style.width = w + 'px';
    el.style.height = h + 'px';
    el.style.left = Math.max(10, window.innerWidth - w - 380) + 'px';
    el.style.top = Math.max(50, window.innerHeight - h - 50) + 'px';
  }
  drawSlice();
}

$('popClose').onclick = function () { $('pop').hidden = true; };

// both floating windows are moved by dragging their bar
var popDrag = null;
function dragByBar(bar, el) {
  bar.addEventListener('mousedown', function (e) {
    if (e.target.tagName === 'BUTTON') return;
    var r = el.getBoundingClientRect();
    popDrag = { el: el, dx: e.clientX - r.left, dy: e.clientY - r.top };
    e.preventDefault();
  });
}
dragByBar($('popBar'), $('pop'));
dragByBar($('pop2Bar'), $('pop2'));
window.addEventListener('mousemove', function (e) {
  if (!popDrag) return;
  popDrag.el.style.left = Math.max(0, e.clientX - popDrag.dx) + 'px';
  popDrag.el.style.top = Math.max(0, e.clientY - popDrag.dy) + 'px';
});
window.addEventListener('mouseup', function () { popDrag = null; });

$('popCanvas').addEventListener('mousemove', function (e) {
  popMouse = e.clientX - $('popCanvas').getBoundingClientRect().left;
  drawSlice();
});
$('popCanvas').addEventListener('mouseleave', function () { popMouse = null; drawSlice(); });
new ResizeObserver(function () { if (!$('pop').hidden) drawSlice(); }).observe($('pop'));


// ---------- live search (needs server.py) ----------

var hasServer = false;
var liveSample = null;
var liveTimer = null;
var liveStep = -1;
var liveBusy = false;

fetch('/api/status').then(function (r) { return r.ok ? r.json() : null; }).then(function (j) {
  if (j && 'running' in j) { hasServer = true; if (selA >= 0) renderInfo(); }
}).catch(function () {});

// one button for every search that run.py also did (method + measure).
// the number of renders comes from the select next to them.
function liveChoices() {
  var a = samples[selA];
  var t = run.targets[a && a.tid >= 0 ? a.tid : 0];
  // external = a match from the paper, it can not be run again here.
  // synth = a match of our second synth. the server runs our own synth, so not that one either
  return t.runs.filter(function (r) { return !r.rerun && !r.external && !r.synth; });
}

function renderLiveButtons() {
  var box = $('liveBtns');
  box.innerHTML = '';
  liveChoices().forEach(function (r) {
    var btn = document.createElement('button');
    btn.textContent = runLabel({ method: r.method, loss: r.loss, main: r.main });
    btn.disabled = !hasServer || !!liveTimer;
    var lr = liveSample ? liveSample.run : null;
    if (liveTimer && lr.method === r.method && lr.loss === r.loss) btn.className = 'on';
    btn.onclick = function () { liveQueue = []; startLive(r.method, r.loss); };
    box.appendChild(btn);
  });
  $('liveAll').disabled = !hasServer || !!liveTimer;
  $('liveBudget').disabled = !!liveTimer;
  $('curveRun').disabled = !hasServer || !!liveTimer;
  $('curveBudget').disabled = !!liveTimer;
  $('curveStop').hidden = !liveTimer;
  if (!hasServer) $('liveStat').textContent = 'start "python -m analysis_tool.server" and reload to use these';
  $('curveStat').textContent = $('liveStat').textContent;
}

var liveQueue = [];    // searches still waiting when "run all" was pressed
var liveTotal = 0;

async function startLive(method, measure) {
  var a = samples[selA];
  if (!a || a.tid < 0) return;
  var t = run.targets[a.tid];
  var budget = parseInt($('liveBudget').value, 10);
  var res = await fetch('/api/start?target=' + t.file + '&method=' + method + '&measure=' + measure + '&budget=' + budget);
  if (!res.ok) { $('liveStat').textContent = 'a search is already running'; return; }

  // the live match is a normal sample in the list. it gets new audio after every step.
  // an old live match that was stopped half way is thrown out.
  if (liveSample) samples.splice(samples.indexOf(liveSample), 1);
  liveSample = {
    id: nextId++, path: 'live', name: 'live', group: '', live: true, tid: a.tid, order: a.tid * 100 + 90,
    sr: run.sr, data: new Float32Array(run.sr), dur: 1, peak: -100, rms: -100,
    run: { method: method, loss: measure, main: mainLoss(t), budget: budget, live: true,
           params: run.params.map(function () { return 0.5; }), history: [], scores: null, param_error: NaN }
  };
  samples.push(liveSample);
  samples.forEach(function (x, k) { if (x.tid === a.tid && !x.run) selA = k; });
  selB = samples.indexOf(liveSample);
  liveStep = -1;
  stop();
  $('liveStop').hidden = false;
  $('liveStat').textContent = 'starting';
  clearInterval(liveTimer);
  liveTimer = setInterval(pollLive, 250);
  refresh();
}

function queueNote() {
  if (!liveTotal) return '';
  return (liveTotal - liveQueue.length) + ' of ' + liveTotal + '    ';
}

// the search ran to the end and the server saved it: from now on it is a
// normal match of this target, like the ones from run.py
function keepLive(saved) {
  var s = liveSample;
  var t = run.targets[s.tid];
  t.runs = t.runs.filter(function (r) {
    if (r.name !== saved.name) return true;
    // an older run of the same search with the same budget is replaced
    samples.forEach(function (x, k) {
      if (x.run === r) {
        samples.splice(k, 1);
      }
    });
    return false;
  });
  saved.main = mainLoss(t);
  t.runs.push(saved);
  s.live = false;
  s.run = saved;
  s.name = saved.file;
  s.path = 'runs/' + saved.file;
  liveSample = null;
  var aObj = null;
  samples.forEach(function (x) { if (x.tid === s.tid && !x.run) aObj = x; });
  selA = samples.indexOf(aObj);
  selB = samples.indexOf(s);
}

async function pollLive() {
  if (liveBusy) return;
  liveBusy = true;
  try {
    var st = await (await fetch('/api/status')).json();
    if (st.step !== liveStep && st.params) {
      liveStep = st.step;
      var r = liveSample.run;
      var t = run.targets[liveSample.tid];
      r.params = st.params;
      r.history = st.history;
      if (t.true) {
        var e = 0;
        st.params.forEach(function (x, i) { e += Math.abs(x - t.true[i]); });
        r.param_error = e / st.params.length;
      }

      var w = readWav(await (await fetch('/api/best.wav?step=' + st.step)).arrayBuffer());
      var peak = 0, sq = 0;
      for (var k = 0; k < w.data.length; k++) {
        peak = Math.max(peak, Math.abs(w.data[k]));
        sq += w.data[k] * w.data[k];
      }
      liveSample.data = w.data;
      liveSample.id = nextId++;   // new id so the old picture is not reused
      liveSample.peak = 20 * Math.log10(peak + 1e-10);
      liveSample.rms = 10 * Math.log10(sq / w.data.length + 1e-20);
      $('liveStat').textContent = queueNote() + st.renders + ' / ' + st.budget + ' renders    loss ' + st.loss.toPrecision(3);
      if (!playing && !drag) refresh();
    }
    if (!st.running) {
      clearInterval(liveTimer);
      liveTimer = null;
      $('liveStop').hidden = true;
      if (st.saved && liveSample) {
        keepLive(st.saved);
        $('liveStat').textContent += '    done, saved';
      } else {
        $('liveStat').textContent += '    stopped, not saved';
        liveQueue = [];
      }
      refresh();
      if (liveQueue.length) {
        var next = liveQueue.shift();
        startLive(next.method, next.loss);
      } else {
        liveTotal = 0;
      }
    }
  } catch (e) {
    console.log(e);
  }
  $('curveStat').textContent = $('liveStat').textContent;
  liveBusy = false;
}

$('liveStop').onclick = function () { liveQueue = []; liveTotal = 0; fetch('/api/stop'); };
$('liveAll').onclick = function () {
  liveQueue = liveChoices().map(function (r) { return { method: r.method, loss: r.loss }; });
  liveTotal = liveQueue.length;
  var first = liveQueue.shift();
  startLive(first.method, first.loss);
};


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
  if (pixKeys.length > 8) delete pixCache[pixKeys.shift()];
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
    if (!(x > 0)) x = 0;          // also catches a value that is not a number
    else if (x > 255) x = 255;
    d[i * 4] = LUT[x * 3];
    d[i * 4 + 1] = LUT[x * 3 + 1];
    d[i * 4 + 2] = LUT[x * 3 + 2];
    d[i * 4 + 3] = 255;
  }
}

// both spectrograms in one picture: A in blue, B in orange.
// where both have energy the colours add up to white.
var COL_A = [60, 170, 255];
var COL_B = [255, 150, 40];
var COL_A_CSS = 'rgb(60,170,255)';
var COL_B_CSS = 'rgb(255,150,40)';

function paintOverlay(img, pa, pb) {
  var d = img.data;
  for (var i = 0; i < pa.length; i++) {
    var a = (clampDb(pa[i]) + opts.range) / opts.range;
    var b = (clampDb(pb[i]) + opts.range) / opts.range;
    a = a * a;   // squared so the quiet haze stays dark
    b = b * b;
    d[i * 4] = Math.min(255, a * COL_A[0] + b * COL_B[0]);
    d[i * 4 + 1] = Math.min(255, a * COL_A[1] + b * COL_B[1]);
    d[i * 4 + 2] = Math.min(255, a * COL_A[2] + b * COL_B[2]);
    d[i * 4 + 3] = 255;
  }
}

// The picture is written into the canvas pixel by pixel with putImageData.
// It used to be painted on a second canvas and then scaled over with
// drawImage. In Brave that left white stripes at the right and bottom edge.
// If the picture has fewer points than the canvas has pixels (the caps on
// cols and rows), every pixel takes the nearest point.
function putPicture(g, small, cols, rows, x0, y0, W, H) {
  var img = g.createImageData(W, H);
  var d = img.data;
  if (W === cols && H === rows) {
    d.set(small);
  } else {
    var src = new Uint32Array(small.buffer);
    var dst = new Uint32Array(d.buffer);
    var cx = new Int32Array(W);
    for (var x = 0; x < W; x++) cx[x] = Math.min(cols - 1, Math.floor((x + 0.5) * cols / W));
    for (var y = 0; y < H; y++) {
      var row = Math.min(rows - 1, Math.floor((y + 0.5) * rows / H)) * cols;
      for (x = 0; x < W; x++) dst[y * W + x] = src[row + cx[x]];
    }
  }
  g.putImageData(img, x0, y0);
}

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

  // spectrogram or overlay
  var pix = spectroPixels(s, cols, rows);
  p.isOver = p.key === 'b' && opts.bMode === 'over';
  var img = { data: new Uint8ClampedArray(cols * rows * 4) };
  if (p.isOver) {
    var pa = spectroPixels(samples[selA], cols, rows);
    var diff = new Float32Array(pix.length);
    for (var i = 0; i < pix.length; i++) diff[i] = clampDb(pa[i]) - clampDb(pix[i]);
    paintOverlay(img, pa, pix);
    p.pix = diff;
  } else {
    paintSpec(img, pix);
    p.pix = pix;
  }
  // putImageData counts in canvas pixels and ignores the scale set above
  var px0 = Math.round(ML * dpr), py0 = Math.round(sy * dpr);
  putPicture(g, img.data, cols, rows, px0, py0,
             Math.round((ML + pw) * dpr) - px0, Math.round((sy + sh) * dpr) - py0);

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
  drawSlice();
}

// how different A and B are in the part that is on screen:
// mean absolute difference of the two spectrograms in dB
function updateDist() {
  if (selB < 0) { $('dist').textContent = ''; $('legend').hidden = true; return; }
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

  if (!drag && !hover && lastT !== null && lastT >= v.t0 && lastT <= v.t1) {
    // the mouse has left the plots: mark where the spectrum plot is taken
    var mx = Math.round(xOf(lastT)) + 0.5;
    g.strokeStyle = 'rgba(255,255,255,0.5)';
    g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(mx, 0); g.lineTo(mx, bottom); g.stroke();
    g.setLineDash([]);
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
  if (!hover || selA < 0) { el.textContent = ''; return; }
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
    if (p.isOver) txt += '    A - B ' + (val >= 0 ? '+' : '') + val.toFixed(1) + ' dB';
    else txt += '    ' + Math.max(val, -199).toFixed(1) + ' dB';
  }
  el.textContent = txt;
}

['a', 'b'].forEach(function (key) {
  var p = panels[key];

  p.over.addEventListener('mousemove', function (e) {
    var r = p.over.getBoundingClientRect();
    hover = { key: key, t: mouseTime(p, e), y: e.clientY - r.top };
    lastT = hover.t;
    setReadout();
    if (!drag) drawOvers();
    drawSlice();
  });

  p.over.addEventListener('mouseleave', function () {
    hover = null;
    setReadout();
    drawOvers();
    drawSlice();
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

// plays a whole sound from the start, for the play buttons outside the two plots
function playWhole(s) {
  stop();
  var ctx = getCtx();
  if (ctx.state === 'suspended') ctx.resume();
  var buf = ctx.createBuffer(1, s.data.length, s.sr);
  buf.getChannelData(0).set(s.data);
  var src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start(0);
  playing = { src: src, key: 'list', t0: 0, started: ctx.currentTime };
  src.onended = function () { playing = null; };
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
$('modeOver').onclick = function () { opts.bMode = 'over'; refresh(); };
$('clearB').onclick = function () { stop(); selB = -1; view = null; refresh(); };
$('filter').oninput = renderList;

$('openBtn').onclick = function () { $('folderInput').click(); };
$('folderInput').onchange = function () {
  addFiles(this.files);
  this.value = '';
};

// a row from the list dropped on plot A or B
function isRowDrag(e) {
  return Array.prototype.indexOf.call(e.dataTransfer.types, 'Files') < 0;
}

[[panels.a.el, 'a'], [panels.b.el, 'b'], [$('dropB'), 'b']].forEach(function (pair) {
  var el = pair[0], key = pair[1];
  el.addEventListener('dragover', function (e) {
    if (!isRowDrag(e)) return;
    e.preventDefault();
    el.classList.add('hot');
  });
  el.addEventListener('dragleave', function () { el.classList.remove('hot'); });
  el.addEventListener('drop', function (e) {
    el.classList.remove('hot');
    var d = e.dataTransfer.getData('text/plain');
    if (d.indexOf('sample:') !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    var i = parseInt(d.slice(7), 10);
    stop();
    if (key === 'a') {
      if (i === selB) selB = -1;
      if (i !== selA) view = null;
      selA = i;
    } else if (i !== selA) {
      selB = i;
    }
    $('dropB').hidden = true;
    refresh();
  });
});

var mainEl = document.querySelector('main');
window.addEventListener('dragover', function (e) {
  if (isRowDrag(e)) return;
  e.preventDefault();
  mainEl.classList.add('dragover');
});
window.addEventListener('dragleave', function (e) {
  if (!e.relatedTarget) mainEl.classList.remove('dragover');
});
window.addEventListener('drop', function (e) {
  if (isRowDrag(e)) return;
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
      if (at >= 0 && at < visible.length) choose(visible[at]);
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
  } else if (e.key === 'o' && selB >= 0) {
    opts.bMode = opts.bMode === 'over' ? 'spec' : 'over';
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

// ---------- for a page that shows this viewer inside a frame ----------

// true when the sounds are loaded and one is open
window.viewerReady = function () { return !!run && samples.length > 0 && selA >= 0; };

// open one sound and one of its matches. name is the name of the run in results.json,
// or nothing for the sound alone. mode 'over' lays target and match over each other
window.showPair = function (targetId, name, mode) {
  if (!run) return false;
  var ti = -1;
  run.targets.forEach(function (t, k) { if (t.id === targetId) ti = k; });
  var a = -1, b = -1;
  samples.forEach(function (s, k) {
    if (s.tid !== ti) return;
    if (!s.run) a = k;
    else if (name && s.run.name === name && !s.run.rerun && !s.run.live) b = k;
  });
  if (a < 0) return false;
  if (b >= 0 && /^paper_/.test(targetId) && !samples[b].run.synth && !/^paper_/.test(name)) showOwn = true;
  choose(b >= 0 ? b : a);
  opts.bMode = mode === 'over' && b >= 0 ? 'over' : 'spec';
  refresh();
  var row = document.querySelector('#list .item.' + (b >= 0 ? 'isB' : 'isA'));
  if (row) row.scrollIntoView({ block: 'center' });
  return true;
};
