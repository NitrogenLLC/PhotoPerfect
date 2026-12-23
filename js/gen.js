/* PhotoPerfect: Generate mode. Runs an image model fully on this device with ONNX Runtime Web (WebGPU, falling back to wasm).
 * The model is NOT bundled. Host it under models/tryon/ (see models/tryon/README.md). It downloads once and is cached on the device.
 * Contract: float32 NCHW. Inputs person[1,3,H,W], garment[1,3,H,W], mask[1,1,H,W]; first output image[1,3,H,W]. */
(function () {
  'use strict';
  var M = window.M = window.M || {};
  var MANIFEST = 'models/tryon/manifest.json', CACHE = 'mirrored-models';
  var state = 'unknown', cfg = null, session = null, sessionP = null, listeners = [];

  function setState(s) { state = s; listeners.forEach(function (f) { try { f(s); } catch (e) { /* ignore */ } }); }
  function fail(code, msg) { var e = new Error(msg || code); e.code = code; e.userMessage = msg; return e; }
  function abs(u, base) { return new URL(u, base).href; }

  /* Is there a model installed next to the app? */
  var HF_MANIFEST = 'https://huggingface.co/NitrogenLLC/photoperfect-sdxs-onnx/resolve/main/manifest.json';
  function parse(j, base) {
    if (!j) return false;
    if (j.type === 'refine') {
      var R = function (f) { return abs(f, base); };
      var c = { type: 'refine', name: j.name || 'refine', version: String(j.version || '1'), size: j.size || 512,
        unet: R(j.unet), enc: R(j.vaeEncoder), dec: R(j.vaeDecoder), prompt: R(j.promptEmbeds), pdims: j.promptDims || [1, 77, 768],
        ts: j.timesteps || [500], ab: j.alphasCumprod || [], fp16: !!j.fp16, pred: j.predictionType || 'epsilon', seed: j.seed == null ? 7 : j.seed,
        dilate: j.dilate == null ? 0.02 : j.dilate };
      if (!c.ab.length || c.ab.length !== c.ts.length) return false;
      cfg = c; return true;
    }
    if (!j.model) return false;
    cfg = { type: 'tryon',
      name: j.name || 'tryon', version: String(j.version || '1'), width: j.width || 512, height: j.height || 768,
      model: abs(j.model, base), external: (j.externalData || []).map(function (f) { return { path: f, url: abs(f, abs(j.model, base)) }; }),
      inPerson: (j.inputs && j.inputs.person) || 'person', inGarment: (j.inputs && j.inputs.garment) || 'garment', inMask: (j.inputs && j.inputs.mask) || 'mask',
      output: j.output || null, range: j.range === '0..1' ? 0 : 1, composite: j.composite !== false, dilate: j.dilate == null ? 0.03 : j.dilate
    };
    return true;
  }

  /* Is there a model? Look next to the app first; if that manifest is missing or incomplete, use the public one on Hugging Face. */
  function probe() {
    if (cfg) return Promise.resolve(state);
    function tryUrl(u) {
      return fetch(u, { cache: 'no-store' }).then(function (r) { if (!r.ok) throw 0; return r.json(); })
        .then(function (j) { return parse(j, abs(u, location.href)); }).catch(function () { return false; });
    }
    return tryUrl(MANIFEST).then(function (ok) { return ok || tryUrl(HF_MANIFEST); }).then(function (ok) {
      setState(ok ? 'ready' : 'missing'); return state;
    });
  }

  /* Download once, then serve from the device cache. */
  function getBytes(url, key, onProgress, label) {
    var open = ('caches' in window) ? caches.open(CACHE) : Promise.reject();
    return open.then(function (c) { return c.match(key).then(function (hit) { return hit ? hit.arrayBuffer() : Promise.reject(); }); })
      .catch(function () {
        return fetch(url).then(function (r) {
          if (!r.ok) throw fail('download', 'Could not download the model.');
          var total = +r.headers.get('content-length') || 0, got = 0, chunks = [];
          if (!r.body || !r.body.getReader) return r.arrayBuffer();
          var rd = r.body.getReader();
          return (function pump() {
            return rd.read().then(function (x) {
              if (x.done) { var out = new Uint8Array(got), o = 0; chunks.forEach(function (c) { out.set(c, o); o += c.length; }); return out.buffer; }
              chunks.push(x.value); got += x.value.length;
              if (onProgress) onProgress(label + (total ? ' ' + Math.round(got / total * 100) + '%' : ' ' + Math.round(got / 1048576) + ' MB'), total ? got / total : null);
              return pump();
            });
          })();
        }).then(function (buf) {
          if ('caches' in window) { try { caches.open(CACHE).then(function (c) { return c.put(key, new Response(buf.slice(0))); }).catch(function () { /* too big to cache */ }); } catch (e) { /* ignore */ } }
          return buf;
        });
      });
  }

  function loadOrt() {
    if (window.ort) return Promise.resolve(window.ort);
    return new Promise(function (res, rej) {
      var s = document.createElement('script'); s.src = 'vendor/ort/ort.min.js'; s.onload = function () { res(window.ort); };
      s.onerror = function () { rej(fail('ort', 'Could not load the on-device engine.')); }; document.head.appendChild(s);
    });
  }

  function load(onProgress) {
    if (session) return Promise.resolve(session);
    if (sessionP) return sessionP;
    sessionP = probe().then(function (st) {
      if (st !== 'ready') throw fail('no-model');
      onProgress && onProgress('Starting the on-device engine…', null);
      return loadOrt();
    }).then(function (ort) {
      if (cfg.type === 'refine') return loadRefine(ort, onProgress);
      ort.env.wasm.wasmPaths = abs('vendor/ort/', location.href);
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
      var files = [{ url: cfg.model, key: cfg.model + '#' + cfg.version, label: 'Downloading model' }].concat(cfg.external.map(function (e) { return { url: e.url, key: e.url + '#' + cfg.version, label: 'Downloading weights', path: e.path }; }));
      return files.reduce(function (p, f) {
        return p.then(function (acc) { return getBytes(f.url, f.key, onProgress, f.label).then(function (b) { acc.push({ f: f, b: b }); return acc; }); });
      }, Promise.resolve([])).then(function (got) {
        onProgress && onProgress('Preparing the model…', null);
        var eps = navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];
        var opts = { executionProviders: eps, graphOptimizationLevel: 'all' };
        var ext = got.filter(function (g) { return g.f.path; }).map(function (g) { return { path: g.f.path, data: new Uint8Array(g.b) }; });
        if (ext.length) opts.externalData = ext;
        return ort.InferenceSession.create(new Uint8Array(got[0].b), opts).catch(function (e) {
          if (eps.length > 1) { opts.executionProviders = ['wasm']; return ort.InferenceSession.create(new Uint8Array(got[0].b), opts); }
          throw e;
        });
      });
    }).then(function (s) { session = s; return s; }).catch(function (e) {
      sessionP = null; if (e && e.code !== 'no-model') setState('failed'); throw e && e.code ? e : fail('load', 'This device could not start the model. ' + why(e));
    });
    return sessionP;
  }

  function why(e) { var m = String((e && (e.message || e)) || 'unknown'); return m.replace(/\s+/g, ' ').slice(0, 170); }
  function mkSession(ort, buf, name) {
    var u = new Uint8Array(buf), first = null;
    function wasm() {
      return ort.InferenceSession.create(u, { executionProviders: ['wasm'] });
    }
    function bad(e) {
      if (window.console) console.error('PhotoPerfect: could not start ' + name, e, first);
      var d = first ? 'WebGPU: ' + why(first) + ' | CPU: ' + why(e) : why(e);
      throw fail('load', 'Could not start the ' + name + ' model. ' + d);
    }
    if (!navigator.gpu) return wasm().catch(bad);
    return ort.InferenceSession.create(u, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' })
      .catch(function (e) { first = e; return wasm(); }).catch(bad);
  }
  function loadRefine(ort, onProgress) {
    ort.env.wasm.wasmPaths = abs('vendor/ort/', location.href);
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    if (cfg.fp16 && !navigator.gpu) return Promise.reject(fail('nogpu', 'Generate needs a browser with WebGPU. Try a recent Chrome, or use Overlay.'));
    var parts = [['enc', 'Downloading image encoder'], ['dec', 'Downloading image decoder'], ['prompt', 'Downloading settings'], ['unet', 'Downloading model']], got = {};
    return parts.reduce(function (p, x) {
      return p.then(function () { return getBytes(cfg[x[0]], cfg[x[0]] + '#' + cfg.version, onProgress, x[1]).then(function (b) { got[x[0]] = b; }); });
    }, Promise.resolve()).then(function () {
      onProgress && onProgress('Preparing the model…', null);
      return mkSession(ort, got.enc, 'image encoder').then(function (e) { got.encS = e; return mkSession(ort, got.dec, 'image decoder'); })
        .then(function (d) { got.decS = d; return mkSession(ort, got.unet, 'main'); });
    }).then(function (u) {
      var pe = new Float32Array(got.prompt.slice(0));
      return { refine: true, enc: got.encS, dec: got.decS, unet: u, prompt: new ort.Tensor('float32', pe, cfg.pdims) };
    });
  }

  /* ---- image <-> tensor helpers ---- */
  function mk(w, h) { var c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
  function box(sw, sh, W, H) { var s = Math.min(W / sw, H / sh), w = Math.round(sw * s), h = Math.round(sh * s); return { x: Math.round((W - w) / 2), y: Math.round((H - h) / 2), w: w, h: h }; }
  function contain(src, W, H, fill) {
    var c = mk(W, H), x = c.getContext('2d'), b = box(src.width, src.height, W, H);
    x.fillStyle = fill; x.fillRect(0, 0, W, H); x.imageSmoothingQuality = 'high'; x.drawImage(src, b.x, b.y, b.w, b.h); return { canvas: c, box: b };
  }
  function toTensor(ort, c, range) {
    var W = c.width, H = c.height, d = c.getContext('2d').getImageData(0, 0, W, H).data, n = W * H, f = new Float32Array(3 * n), i;
    for (i = 0; i < n; i++) {
      var r = d[i * 4] / 255, g = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255;
      if (range) { r = r * 2 - 1; g = g * 2 - 1; b = b * 2 - 1; }
      f[i] = r; f[n + i] = g; f[2 * n + i] = b;
    }
    return new ort.Tensor('float32', f, [1, 3, H, W]);
  }
  function maskTensor(ort, c) {
    var W = c.width, H = c.height, d = c.getContext('2d').getImageData(0, 0, W, H).data, n = W * H, f = new Float32Array(n);
    for (var i = 0; i < n; i++) f[i] = d[i * 4 + 3] > 127 ? 1 : 0;
    return new ort.Tensor('float32', f, [1, 1, H, W]);
  }
  function fromTensor(t, range) {
    var dims = t.dims, H = dims[dims.length - 2], W = dims[dims.length - 1], n = W * H, d = t.data, c = mk(W, H), x = c.getContext('2d'), im = x.createImageData(W, H);
    for (var i = 0; i < n; i++) for (var k = 0; k < 3; k++) {
      var v = d[k * n + i]; v = range ? (v + 1) * 127.5 : v * 255; im.data[i * 4 + k] = v < 0 ? 0 : v > 255 ? 255 : v;
      im.data[i * 4 + 3] = 255;
    }
    x.putImageData(im, 0, 0); return c;
  }
  function drawL(x, L, grow) {
    x.save(); x.translate(L.x, L.y); x.rotate(L.rot * Math.PI / 180); if (L.flip) x.scale(-1, 1); x.drawImage(L.img, -L.w / 2 - grow, -L.h / 2 - grow, L.w + 2 * grow, L.h + 2 * grow); x.restore();
  }
  /* Where the garment goes, in the photo's own pixels. Grown a little so the model has room to blend the edges. */
  function silhouette(L, W, H, dil) {
    var c = mk(W, H), x = c.getContext('2d'), g = Math.round(dil);
    var t = mk(W, H), tx = t.getContext('2d'); drawL(tx, L, 0);
    tx.globalCompositeOperation = 'source-in'; tx.fillStyle = '#fff'; tx.fillRect(0, 0, W, H);
    x.drawImage(t, 0, 0);
    for (var a = 0; a < 8; a++) { var an = a * Math.PI / 4; x.drawImage(t, Math.cos(an) * g, Math.sin(an) * g); }
    return c;
  }
  function soften(m, px) {      /* portable blur: shrink then stretch (Safari has no canvas filter) */
    var f = Math.max(2, Math.round(px)), s = mk(Math.max(1, Math.round(m.width / f)), Math.max(1, Math.round(m.height / f)));
    var sx = s.getContext('2d'); sx.imageSmoothingQuality = 'high'; sx.drawImage(m, 0, 0, s.width, s.height);
    var o = mk(m.width, m.height), ox = o.getContext('2d'); ox.imageSmoothingQuality = 'high'; ox.drawImage(s, 0, 0, o.width, o.height); return o;
  }
  function garmentSheet(L, W, H) {
    var g = contain(L.img, Math.round(W * 0.9), Math.round(H * 0.9), 'rgba(0,0,0,0)').canvas, c = mk(W, H), x = c.getContext('2d');
    x.fillStyle = '#fff'; x.fillRect(0, 0, W, H); x.drawImage(g, Math.round(W * 0.05), Math.round(H * 0.05)); return c;
  }

  /* One pass per garment, each starting from the previous result. */
  function pass(ort, sess, person, L, onProgress, label) {
    var W = cfg.width, H = cfg.height, bw = person.width, bh = person.height;
    var dil = Math.max(2, bw * cfg.dilate);
    var sil = silhouette(L, bw, bh, dil), pc = contain(person, W, H, '#808080'), mc = contain(sil, W, H, 'rgba(0,0,0,0)');
    var feeds = {}; feeds[cfg.inPerson] = toTensor(ort, pc.canvas, cfg.range); feeds[cfg.inGarment] = toTensor(ort, garmentSheet(L, W, H), cfg.range); feeds[cfg.inMask] = maskTensor(ort, mc.canvas);
    onProgress && onProgress(label, null);
    return new Promise(function (r) { setTimeout(r, 30); }).then(function () { return sess.run(feeds); }).then(function (out) {
      var key = cfg.output || sess.outputNames[0], res = fromTensor(out[key], cfg.range);
      var b = pc.box, back = mk(bw, bh), bx = back.getContext('2d'); bx.imageSmoothingQuality = 'high'; bx.drawImage(res, b.x, b.y, b.w, b.h, 0, 0, bw, bh);
      if (!cfg.composite) return back;
      var m = soften(sil, Math.max(4, bw * 0.012)), keep = mk(bw, bh), kx = keep.getContext('2d');
      kx.drawImage(back, 0, 0); kx.globalCompositeOperation = 'destination-in'; kx.drawImage(m, 0, 0);
      var o = mk(bw, bh), ox = o.getContext('2d'); ox.drawImage(person, 0, 0); ox.drawImage(keep, 0, 0); return o;
    });
  }

  function rng(seed) { var a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(n, seed) { var r = rng(seed), f = new Float32Array(n); for (var i = 0; i < n; i += 2) { var u = Math.max(r(), 1e-9), v = r(), m = Math.sqrt(-2 * Math.log(u)); f[i] = m * Math.cos(6.283185307 * v); if (i + 1 < n) f[i + 1] = m * Math.sin(6.283185307 * v); } return f; }

  /* Refine: lay the garments on the photo (Overlay), then let a small one-step diffusion model re-render that area. */
  /* Noise level for any timestep (Stable Diffusion's scaled-linear schedule, which SDXS uses). */
  function acp(t) { var s = Math.sqrt(0.00085), e = Math.sqrt(0.012), a = 1, i; for (i = 0; i <= t; i++) { var v = s + (e - s) * i / 999; a *= 1 - v * v; } return a; }
  function runRefine(ort, S, o, prog) {
    var TS = cfg.ts, AB = cfg.ab;
    if (o.t) { TS = [Math.round(o.t)]; AB = [acp(TS[0])]; }
    var bw = o.base.width, bh = o.base.height, SZ = cfg.size, dil = Math.max(2, bw * cfg.dilate);
    var over = mk(bw, bh), ox = over.getContext('2d'); ox.drawImage(o.base, 0, 0);
    var mask = mk(bw, bh), mx = mask.getContext('2d');
    o.layers.forEach(function (L) { drawL(ox, L, 0); var s = silhouette(L, bw, bh, dil); mx.drawImage(s, 0, 0); });
    /* square crop around the garments */
    var sm = mk(128, Math.max(1, Math.round(128 * bh / bw))), sx = sm.getContext('2d'); sx.drawImage(mask, 0, 0, sm.width, sm.height);
    var d = sx.getImageData(0, 0, sm.width, sm.height).data, x0 = sm.width, y0 = sm.height, x1 = -1, y1 = -1, x, y;
    for (y = 0; y < sm.height; y++) for (x = 0; x < sm.width; x++) if (d[(y * sm.width + x) * 4 + 3] > 40) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) throw fail('empty', 'Add a garment first.');
    var k = bw / sm.width, cx = (x0 + x1 + 1) / 2 * k, cy = (y0 + y1 + 1) / 2 * k, side = Math.max((x1 - x0 + 1) * k, (y1 - y0 + 1) * k) * 1.2;
    side = Math.min(Math.max(side, Math.min(bw, bh) * 0.35), Math.min(bw, bh));
    var sx0 = Math.round(Math.min(Math.max(cx - side / 2, 0), bw - side)), sy0 = Math.round(Math.min(Math.max(cy - side / 2, 0), bh - side)), sd = Math.round(side);
    var crop = mk(SZ, SZ), cxx = crop.getContext('2d'); cxx.imageSmoothingQuality = 'high'; cxx.drawImage(over, sx0, sy0, sd, sd, 0, 0, SZ, SZ);
    prog('Encoding…', null);
    return new Promise(function (r) { setTimeout(r, 30); }).then(function () {
      return S.enc.run({ image: toTensor(ort, crop, 1) });
    }).then(function (eo) {
      var lat = eo[S.enc.outputNames[0]], n = lat.data.length, x0t = lat.data, noise = gauss(n, cfg.seed), xt = new Float32Array(n), a = AB[0], i;
      for (i = 0; i < n; i++) xt[i] = Math.sqrt(a) * x0t[i] + Math.sqrt(1 - a) * noise[i];
      var step = 0, pred = x0t;
      function next() {
        if (step >= TS.length) return pred;
        var t = TS[step], ab = AB[step], feeds = { sample: new ort.Tensor('float32', xt, lat.dims), timestep: new ort.Tensor('float32', new Float32Array([t]), [1]), encoder_hidden_states: S.prompt };
        prog('Generating' + (TS.length > 1 ? ' (step ' + (step + 1) + ' of ' + TS.length + ')' : '') + '…', null);
        return new Promise(function (r) { setTimeout(r, 30); }).then(function () { return S.unet.run(feeds); }).then(function (uo) {
          var out = uo[S.unet.outputNames[0]].data, sa = Math.sqrt(ab), sb = Math.sqrt(1 - ab), j;
          pred = new Float32Array(n);
          for (j = 0; j < n; j++) pred[j] = cfg.pred === 'v_prediction' ? sa * xt[j] - sb * out[j] : (xt[j] - sb * out[j]) / sa;
          step++;
          if (step < TS.length) { var an = AB[step], nz = gauss(n, cfg.seed + step); for (j = 0; j < n; j++) xt[j] = Math.sqrt(an) * pred[j] + Math.sqrt(1 - an) * nz[j]; }
          return next();
        });
      }
      return Promise.resolve(next()).then(function (p) { return p; }).then(function (pr) {
        prog('Finishing…', null);
        return S.dec.run({ latents: new ort.Tensor('float32', pr, lat.dims) });
      });
    }).then(function (dout) {
      var res = fromTensor(dout[S.dec.outputNames[0]], 1);
      var up = mk(bw, bh), ux = up.getContext('2d'); ux.imageSmoothingQuality = 'high'; ux.drawImage(res, 0, 0, res.width, res.height, sx0, sy0, sd, sd);
      var m = soften(mask, Math.max(4, bw * 0.01));
      var fin = mk(bw, bh), fx = fin.getContext('2d'); fx.drawImage(over, 0, 0);
      /* Keep the garment's sharp detail (logos, prints, edges) and let the model supply colour, light and shading. */
      function reg(src, sw, sh, sxx, syy, sww, shh) { var c = mk(sd, sd); c.getContext('2d').drawImage(src, sxx, syy, sww, shh, 0, 0, sd, sd); return c; }
      function lp(c) { var q = Math.max(8, Math.round(sd / 9)), a = mk(q, q), b = mk(sd, sd); a.getContext('2d').drawImage(c, 0, 0, q, q); var bx = b.getContext('2d'); bx.imageSmoothingQuality = 'high'; bx.drawImage(a, 0, 0, sd, sd); return b; }
      function px(c) { return c.getContext('2d').getImageData(0, 0, sd, sd).data; }
      var cO = reg(over, bw, bh, sx0, sy0, sd, sd), cG = reg(res, res.width, res.height, 0, 0, res.width, res.height), cM = reg(m, bw, bh, sx0, sy0, sd, sd);
      var dO = px(cO), dG = px(cG), dM = px(cM), lO = px(lp(cO)), lG = px(lp(cG)), outD = fx.createImageData(sd, sd), od = outD.data;
      fin.remix = function (k) {
        k = Math.max(0, Math.min(1, k)); var n = sd * sd, i, j, c, a, v, g, h;
        for (i = 0; i < n; i++) {
          j = i * 4; a = dM[j + 3] / 255;
          for (c = 0; c < 3; c++) {
            g = dG[j + c]; h = lG[j + c] + (dO[j + c] - lO[j + c]);
            v = g * (1 - k) + h * k; v = v < 0 ? 0 : v > 255 ? 255 : v;
            od[j + c] = dO[j + c] * (1 - a) + v * a;
          }
          od[j + 3] = 255;
        }
        fx.putImageData(outD, sx0, sy0);
      };
      fin.remix(0.7);
      return fin;
    });
  }

  /* Classic, instant "worn" look (no model): the garment takes the photo's own light and folds. */
  function runRelight(o, prog) {
    prog('Matching the light…', null);
    var W = o.base.width, H = o.base.height, n = W * H, i, j;
    var gl = mk(W, H), gx = gl.getContext('2d'); o.layers.forEach(function (L) { drawL(gx, L, 0); });
    function lpf(c, div) { var q = Math.max(2, Math.round(W / div)), a = mk(q, Math.max(2, Math.round(H * q / W))), b = mk(W, H); a.getContext('2d').imageSmoothingQuality = 'high'; a.getContext('2d').drawImage(c, 0, 0, a.width, a.height); var bx = b.getContext('2d'); bx.imageSmoothingQuality = 'high'; bx.drawImage(a, 0, 0, W, H); return b; }
    function px(c) { return c.getContext('2d').getImageData(0, 0, W, H).data; }
    var P = px(o.base), G = px(gl), L1 = px(lpf(o.base, 14)), L2 = px(lpf(o.base, 45));
    var yP = new Float32Array(n), y1 = new Float32Array(n), y2 = new Float32Array(n), sum = 0, cnt = 0;
    for (i = 0; i < n; i++) {
      j = i * 4;
      yP[i] = 0.299 * P[j] + 0.587 * P[j + 1] + 0.114 * P[j + 2];
      y1[i] = 0.299 * L1[j] + 0.587 * L1[j + 1] + 0.114 * L1[j + 2];
      y2[i] = 0.299 * L2[j] + 0.587 * L2[j + 1] + 0.114 * L2[j + 2];
      if (G[j + 3] > 128) { sum += y1[i]; cnt++; }
    }
    if (!cnt) throw fail('empty', 'Add a garment first.');
    var ref = Math.max(20, sum / cnt);
    var fin = mk(W, H), fx = fin.getContext('2d'), od = fx.createImageData(W, H), d = od.data;
    fin.remix = function (k) {
      k = Math.max(0, Math.min(1, k));
      for (var i = 0, j, a, c, ill, hf, v; i < n; i++) {
        j = i * 4; a = G[j + 3] / 255;
        if (a === 0) { d[j] = P[j]; d[j + 1] = P[j + 1]; d[j + 2] = P[j + 2]; d[j + 3] = 255; continue; }
        ill = y1[i] / ref; ill = ill < 0.55 ? 0.55 : ill > 1.5 ? 1.5 : ill; ill = 1 + (ill - 1) * k;
        hf = (yP[i] - y2[i]) * k * 0.9;
        for (c = 0; c < 3; c++) { v = G[j + c] * ill + hf; v = v < 0 ? 0 : v > 255 ? 255 : v; d[j + c] = P[j + c] * (1 - a) + v * a; }
        d[j + 3] = 255;
      }
      fx.putImageData(od, 0, 0);
    };
    fin.remix(0.8);
    return Promise.resolve(fin);
  }

  function run(o) {
    var prog = o.onProgress || function () { };
    if (!o.ai) return runRelight(o, prog);
    return load(prog).then(function (sess) {
      if (sess && sess.refine) return runRefine(window.ort, sess, o, prog);
      var ort = window.ort, cur = mk(o.base.width, o.base.height); cur.getContext('2d').drawImage(o.base, 0, 0);
      var ls = o.layers.slice(), n = ls.length;
      return ls.reduce(function (p, L, i) {
        return p.then(function (person) { return pass(ort, sess, person, L, prog, 'Generating ' + (n > 1 ? '(' + (i + 1) + ' of ' + n + ') ' : '') + L.name + '…'); });
      }, Promise.resolve(cur));
    });
  }

  M.gen = { _get: getBytes, _ort: loadOrt, _gauss: gauss, _drawL: drawL, probe: probe, load: load, run: run, status: function () { return state; }, onState: function (f) { listeners.push(f); }, _cfg: function () { return cfg; } };
})();
