// quick checks for dsp.js.  run:  node test_dsp.js

var dsp = require('./dsp.js');
var fs = require('fs');

function check(name, ok) {
  console.log((ok ? 'ok    ' : 'FAIL  ') + name);
  if (!ok) process.exitCode = 1;
}

// 1. fft against a slow dft
var n = 64;
var re = new Float64Array(n), im = new Float64Array(n);
var x = [];
for (var i = 0; i < n; i++) { x.push(Math.sin(i * 0.7) + 0.3 * Math.cos(i * 2.1)); re[i] = x[i]; }
dsp.fft(re, im);
var worst = 0;
for (var k = 0; k < n; k++) {
  var sr = 0, si = 0;
  for (i = 0; i < n; i++) {
    sr += x[i] * Math.cos(-2 * Math.PI * k * i / n);
    si += x[i] * Math.sin(-2 * Math.PI * k * i / n);
  }
  worst = Math.max(worst, Math.abs(sr - re[k]), Math.abs(si - im[k]));
}
check('fft matches dft (max error ' + worst.toExponential(1) + ')', worst < 1e-9);

// 2. a full scale 1 kHz sine should peak at 0 dB in the 1 kHz bin
var rate = 16000, nfft = 4096;
var sig = new Float32Array(rate);
for (i = 0; i < rate; i++) sig[i] = Math.sin(2 * Math.PI * 1000 * i / rate);
var db = dsp.makeSpectrum(1024, nfft)(sig, 8000);
var best = 0;
for (k = 1; k < db.length; k++) if (db[k] > db[best]) best = k;
var peakHz = best * rate / nfft;
check('sine peak at ' + peakHz.toFixed(1) + ' Hz, ' + db[best].toFixed(2) + ' dB',
  Math.abs(peakHz - 1000) < 4 && Math.abs(db[best]) < 0.1);

// 3. wav reader on one of the example files
if (fs.existsSync('../runs/t00_target.wav')) {
  var b = fs.readFileSync('../runs/t00_target.wav');
  var w = dsp.readWav(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  var peak = 0;
  for (i = 0; i < w.data.length; i++) peak = Math.max(peak, Math.abs(w.data[i]));
  check('wav: ' + w.sr + ' Hz, ' + w.data.length + ' samples, peak ' + peak.toFixed(3),
    w.sr === 16000 && w.data.length === 16000 && Math.abs(peak - 0.9) < 0.01);
} else {
  console.log('skip  wav test, run run.py first');
}
