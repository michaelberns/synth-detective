// fft, spectrum and wav reading. plain js, no libraries.

var fftTables = {};

function getTable(n) {
  if (!fftTables[n]) {
    var cos = new Float64Array(n / 2);
    var sin = new Float64Array(n / 2);
    for (var i = 0; i < n / 2; i++) {
      cos[i] = Math.cos(-2 * Math.PI * i / n);
      sin[i] = Math.sin(-2 * Math.PI * i / n);
    }
    fftTables[n] = { cos: cos, sin: sin };
  }
  return fftTables[n];
}

// in place radix 2 fft, n has to be a power of 2
function fft(re, im) {
  var n = re.length;
  var t = getTable(n);
  var i, j, k, tmp;

  // bit reversal
  for (i = 1, j = 0; i < n; i++) {
    var bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }

  for (var len = 2; len <= n; len <<= 1) {
    var half = len >> 1;
    var step = n / len;
    for (i = 0; i < n; i += len) {
      for (k = 0; k < half; k++) {
        var wr = t.cos[k * step];
        var wi = t.sin[k * step];
        var a = i + k;
        var b = a + half;
        var xr = re[b] * wr - im[b] * wi;
        var xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

function hann(n) {
  var w = new Float64Array(n);
  for (var i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
  return w;
}

// returns a function that gives the dB spectrum of one frame centred on a sample.
// the frame is zero padded to nfft so the picture is smooth in frequency.
// scaled so that a full scale sine comes out at 0 dB.
function makeSpectrum(win, nfft) {
  var w = hann(win);
  var wsum = 0;
  for (var i = 0; i < win; i++) wsum += w[i];
  var re = new Float64Array(nfft);
  var im = new Float64Array(nfft);
  var bins = nfft / 2 + 1;
  var out = new Float32Array(bins);
  var scale = (2 / wsum) * (2 / wsum);

  return function (x, center) {
    re.fill(0);
    im.fill(0);
    var start = center - (win >> 1);
    for (var i = 0; i < win; i++) {
      var k = start + i;
      if (k >= 0 && k < x.length) re[i] = x[k] * w[i];
    }
    fft(re, im);
    for (var b = 0; b < bins; b++) {
      var p = (re[b] * re[b] + im[b] * im[b]) * scale;
      out[b] = 10 * Math.log10(p + 1e-20);
    }
    return out;
  };
}

// reads a wav file from an ArrayBuffer and keeps its own sample rate.
// (decodeAudioData would resample everything to the sound card rate)
// returns { sr, data } with data mixed down to mono, or null if it is not a wav we can read.
function readWav(buf) {
  var dv = new DataView(buf);
  if (dv.byteLength < 44) return null;
  if (dv.getUint32(0, false) !== 0x52494646) return null; // "RIFF"
  if (dv.getUint32(8, false) !== 0x57415645) return null; // "WAVE"

  var pos = 12;
  var fmt = null;
  var dataPos = -1, dataLen = 0;
  while (pos + 8 <= dv.byteLength) {
    var id = dv.getUint32(pos, false);
    var size = dv.getUint32(pos + 4, true);
    if (id === 0x666d7420) { // "fmt "
      fmt = {
        format: dv.getUint16(pos + 8, true),
        channels: dv.getUint16(pos + 10, true),
        sr: dv.getUint32(pos + 12, true),
        bits: dv.getUint16(pos + 22, true)
      };
      // WAVE_FORMAT_EXTENSIBLE, the real format is in the sub format field
      if (fmt.format === 0xfffe && size >= 26) fmt.format = dv.getUint16(pos + 32, true);
    } else if (id === 0x64617461) { // "data"
      dataPos = pos + 8;
      dataLen = Math.min(size, dv.byteLength - dataPos);
      break;
    }
    pos += 8 + size + (size % 2);
  }
  if (!fmt || dataPos < 0) return null;
  if (fmt.format !== 1 && fmt.format !== 3) return null;

  var bytes = fmt.bits / 8;
  var frames = Math.floor(dataLen / (bytes * fmt.channels));
  var data = new Float32Array(frames);
  var p = dataPos;
  for (var i = 0; i < frames; i++) {
    var sum = 0;
    for (var c = 0; c < fmt.channels; c++) {
      var v = 0;
      if (fmt.format === 3) {
        v = bytes === 8 ? dv.getFloat64(p, true) : dv.getFloat32(p, true);
      } else if (bytes === 1) {
        v = (dv.getUint8(p) - 128) / 128;
      } else if (bytes === 2) {
        v = dv.getInt16(p, true) / 32768;
      } else if (bytes === 3) {
        v = ((dv.getInt8(p + 2) << 16) | (dv.getUint8(p + 1) << 8) | dv.getUint8(p)) / 8388608;
      } else if (bytes === 4) {
        v = dv.getInt32(p, true) / 2147483648;
      }
      sum += v;
      p += bytes;
    }
    data[i] = sum / fmt.channels;
  }
  return { sr: fmt.sr, data: data };
}

// so the node test can load this file too
if (typeof module !== 'undefined') {
  module.exports = { fft: fft, hann: hann, makeSpectrum: makeSpectrum, readWav: readWav };
}
