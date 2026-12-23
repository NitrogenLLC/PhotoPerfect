/* PhotoPerfect: realistic try-on with FASHN VTON v1.5 (Apache-2.0, https://github.com/fashn-AI/fashn-vton-1.5), run on this device.
 * Body pose uses DWPose (Apache-2.0), the same as the original pipeline. Everything stays on the device; the model files are downloaded once and cached. */
(function () {
  'use strict';
  var G = typeof window !== 'undefined' ? window : globalThis;
  var M = G.M = G.M || {};
  var CW = 576, CH = 864, CACHE_NOTE = 'mirrored-models';
  var DEFAULT_BASE = 'https://huggingface.co/NitrogenLLC/photoperfect-sdxs-onnx/resolve/main/fashn/';
  var man = null, base = null, state = 'unknown', sess = null, sessP = null;

  function fail(code, msg) { var e = new Error(msg || code); e.code = code; e.userMessage = msg; return e; }
  function why(e) { return String((e && (e.message || e)) || 'unknown').replace(/\s+/g, ' ').slice(0, 170); }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function mk(w, h) { var c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
  function tick() { return new Promise(function (r) { setTimeout(r, 20); }); }

  /* ======================= pure helpers (also unit-tested in Node) ======================= */

  /* Rectified-flow time schedule (0 -> 1), time-shifted. */
  function schedule(n, mu) {
    var ts = [], m = -mu, i, t;
    for (i = 0; i <= n; i++) { t = 1 - i / n; ts.push(Math.exp(m) / (Math.exp(m) + (1 / t - 1))); }
    return ts.reverse();
  }

  function nms(boxes, scores, thr) {
    var order = scores.map(function (s, i) { return i; }).sort(function (a, b) { return scores[b] - scores[a]; }), keep = [];
    var area = boxes.map(function (b) { return (b[2] - b[0] + 1) * (b[3] - b[1] + 1); });
    while (order.length) {
      var i = order.shift(); keep.push(i);
      order = order.filter(function (j) {
        var xx1 = Math.max(boxes[i][0], boxes[j][0]), yy1 = Math.max(boxes[i][1], boxes[j][1]), xx2 = Math.min(boxes[i][2], boxes[j][2]), yy2 = Math.min(boxes[i][3], boxes[j][3]);
        var w = Math.max(0, xx2 - xx1 + 1), h = Math.max(0, yy2 - yy1 + 1), inter = w * h;
        return inter / (area[i] + area[j] - inter) <= thr;
      });
    }
    return keep;
  }

  /* YOLOX output [N,85] -> person boxes in original image pixels. */
  function yoloBoxes(data, ratio) {
    var strides = [8, 16, 32], idx = 0, boxes = [], scores = [], s, gy, gx, row, cx, cy, w, h, sc, r;
    for (var l = 0; l < 3; l++) {
      s = strides[l]; var n = 640 / s;
      for (gy = 0; gy < n; gy++) for (gx = 0; gx < n; gx++) {
        row = idx * 85; idx++;
        sc = data[row + 4] * data[row + 5];
        if (!(sc > 0.1)) continue;
        cx = (data[row] + gx) * s; cy = (data[row + 1] + gy) * s; w = Math.exp(data[row + 2]) * s; h = Math.exp(data[row + 3]) * s;
        boxes.push([(cx - w / 2) / ratio, (cy - h / 2) / ratio, (cx + w / 2) / ratio, (cy + h / 2) / ratio]); scores.push(sc);
      }
    }
    var keep = nms(boxes, scores, 0.45), out = [];
    keep.forEach(function (k) { if (scores[k] > 0.3) out.push(boxes[k]); });
    return out;
  }

  /* RTMPose box -> crop geometry. */
  function boxToCS(b) {
    var cx = (b[0] + b[2]) * 0.5, cy = (b[1] + b[3]) * 0.5, sw = (b[2] - b[0]) * 1.25, sh = (b[3] - b[1]) * 1.25, ar = 288 / 384;
    if (sw > sh * ar) sh = sw / ar; else sw = sh * ar;
    return { cx: cx, cy: cy, sw: sw, sh: sh };
  }

  /* SimCC output -> 133 keypoints (x,y,score) in image pixels. */
  function decodeSimcc(sx, sy, K, wx, wy, cs) {
    var kp = [], k, i, bx, by, vx, vy, v, x, y;
    for (k = 0; k < K; k++) {
      bx = 0; vx = -Infinity; for (i = 0; i < wx; i++) { v = sx[k * wx + i]; if (v > vx) { vx = v; bx = i; } }
      by = 0; vy = -Infinity; for (i = 0; i < wy; i++) { v = sy[k * wy + i]; if (v > vy) { vy = v; by = i; } }
      var val = Math.min(vx, vy);
      if (val <= 0) { x = -1; y = -1; } else { x = bx; y = by; }
      x /= 2; y /= 2;
      kp.push([x / 288 * cs.sw + cs.cx - cs.sw / 2, y / 384 * cs.sh + cs.cy - cs.sh / 2, val]);
    }
    return kp;
  }

  /* 133 whole-body keypoints -> OpenPose-style 134 (neck inserted, body re-ordered). */
  function toOpenpose(kp) {
    var info = kp.map(function (p) { return p.slice(); });
    var neck = [(info[5][0] + info[6][0]) / 2, (info[5][1] + info[6][1]) / 2, (info[5][2] > 0.3 && info[6][2] > 0.3) ? 1 : 0];
    info.splice(17, 0, neck);
    var mm = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3], op = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17];
    var src = mm.map(function (i) { return info[i].slice(); });
    op.forEach(function (o, j) { info[o] = src[j]; });
    return info;
  }

  /* several people: keep the most prominent one (same rule as the original). */
  function bestPerson(people) {
    if (people.length === 1) return people[0];
    var valid0 = []; for (var j = 1; j < 14; j++) valid0.push(people[0][j][2] > 0.3);
    var sc = people.map(function (p) { var s = 0; for (var j = 1; j < 14; j++) if (p[j][2] > 0.3) s += p[j][2]; return s; });
    var ar = people.map(function (p) {
      var xs = [], ys = [];
      for (var j = 1; j < 14; j++) if (valid0[j - 1]) { if (p[j][0] > 0) xs.push(p[j][0]); if (p[j][1] > 0) ys.push(p[j][1]); }
      if (!xs.length || !ys.length) return 0;
      return (Math.max.apply(null, xs) - Math.min.apply(null, xs)) * (Math.max.apply(null, ys) - Math.min.apply(null, ys));
    });
    var prod = sc.map(function (s, i) { var v = s * ar[i]; return isFinite(v) ? v : 0; });
    var arr = prod.every(function (v) { return v === 0; }) ? sc : prod, bi = 0;
    for (var i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i;
    return people[bi];
  }

  /* keypoints in pixels -> the pose record the drawing code uses (coordinates 0..1, hidden points -1). */
  function poseRecord(info, W, H) {
    var cand = info.map(function (p) { return [p[0] / W, p[1] / H, p[2]]; });
    cand.forEach(function (p) { if (p[2] < 0.3) { p[0] = -1; p[1] = -1; } });
    var subset = []; for (var j = 0; j < 18; j++) subset.push(info[j][2] > 0.3 ? j : -1);
    return {
      cand: cand.slice(0, 18).map(function (p) { return [p[0], p[1]]; }), subset: subset,
      faces: cand.slice(24, 92).map(function (p) { return [p[0], p[1]]; }),
      hands: [cand.slice(92, 113).map(function (p) { return [p[0], p[1]]; }), cand.slice(113).map(function (p) { return [p[0], p[1]]; })]
    };
  }
  var EMPTY_POSE = function () { var c = []; for (var i = 0; i < 18; i++) c.push([-1, -1]); var s = []; for (i = 0; i < 18; i++) s.push(-1); return { cand: c, subset: s, faces: [], hands: [] }; };

  /* grey-scale pose picture, drawn like the original (no anti-aliasing). */
  function drawPoseGray(pose, W, H) {
    var cv = new Uint8Array(W * H), limb = new Uint8Array(W * H), i;
    var limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], [1, 16], [16, 18]];
    var base = []; for (i = 0; i < 18; i++) base.push(Math.floor(20 + (240 - 20) * i / 17));
    function ell(buf, mx, my, a, b, ang, val) {
      var rad = ang * Math.PI / 180, c = Math.cos(rad), s = Math.sin(rad), R = Math.max(a, b) + 1;
      for (var y = Math.max(0, my - R); y <= Math.min(H - 1, my + R); y++) for (var x = Math.max(0, mx - R); x <= Math.min(W - 1, mx + R); x++) {
        var dx = x - mx, dy = y - my, u = dx * c + dy * s, v = -dx * s + dy * c;
        if ((a > 0 ? (u / a) * (u / a) : (u === 0 ? 0 : 9)) + (v / b) * (v / b) <= 1.2) buf[y * W + x] = val;
      }
    }
    function circ(buf, cx, cy, r, val) {
      for (var y = Math.max(0, cy - r); y <= Math.min(H - 1, cy + r); y++) for (var x = Math.max(0, cx - r); x <= Math.min(W - 1, cx + r); x++) if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r) buf[y * W + x] = val;
    }
    function line(buf, x1, y1, x2, y2, val) {
      var dx = x2 - x1, dy = y2 - y1, L2 = dx * dx + dy * dy;
      for (var y = Math.max(0, Math.min(y1, y2) - 2); y <= Math.min(H - 1, Math.max(y1, y2) + 2); y++) for (var x = Math.max(0, Math.min(x1, x2) - 2); x <= Math.min(W - 1, Math.max(x1, x2) + 2); x++) {
        var t = L2 ? clamp(((x - x1) * dx + (y - y1) * dy) / L2, 0, 1) : 0, px = x1 + t * dx, py = y1 + t * dy;
        if ((x - px) * (x - px) + (y - py) * (y - py) <= 2.25) buf[y * W + x] = val;
      }
    }
    var cand = pose.cand, sub = pose.subset;
    for (i = 0; i < 17; i++) {
      var ia = sub[limbSeq[i][0] - 1], ib = sub[limbSeq[i][1] - 1];
      if (ia === -1 || ib === -1) continue;
      var xA = Math.trunc(cand[ia][0] * W), yA = Math.trunc(cand[ia][1] * H), xB = Math.trunc(cand[ib][0] * W), yB = Math.trunc(cand[ib][1] * H);
      var mX = Math.floor((xA + xB) / 2), mY = Math.floor((yA + yB) / 2), len = Math.trunc(Math.hypot(xA - xB, yA - yB));
      var ang = Math.trunc(Math.atan2(yA - yB, xA - xB) * 180 / Math.PI);
      ell(limb, mX, mY, Math.floor(len / 2), 4, ang, base[i]);
    }
    for (i = 0; i < W * H; i++) cv[i] = Math.floor(limb[i] * 0.6);
    var k2l = {};
    limbSeq.forEach(function (ab, li) { (k2l[ab[0]] = k2l[ab[0]] || []).push(li); (k2l[ab[1]] = k2l[ab[1]] || []).push(li); });
    for (var kpi = 1; kpi < 19; kpi++) {
      if (!k2l[kpi]) continue;
      var pg = Math.min(255, Math.trunc(base[k2l[kpi][0]] * 1.3)), idx = sub[kpi - 1];
      if (idx === -1) continue;
      circ(cv, Math.trunc(cand[idx][0] * W), Math.trunc(cand[idx][1] * H), 4, pg);
    }
    var edges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12], [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]];
    pose.hands.forEach(function (pk) {
      edges.forEach(function (e, ie) {
        var x1 = Math.trunc(pk[e[0]][0] * W), y1 = Math.trunc(pk[e[0]][1] * H), x2 = Math.trunc(pk[e[1]][0] * W), y2 = Math.trunc(pk[e[1]][1] * H);
        if (x1 > 0.01 && y1 > 0.01 && x2 > 0.01 && y2 > 0.01) line(cv, x1, y1, x2, y2, Math.floor(160 + (220 - 160) * ie / 19));
      });
      pk.forEach(function (p) { var x = Math.trunc(p[0] * W), y = Math.trunc(p[1] * H); if (x > 0.01 && y > 0.01) circ(cv, x, y, 4, 240); });
    });
    if (pose.faces.length) pose.faces.forEach(function (p) { var x = Math.trunc(p[0] * W), y = Math.trunc(p[1] * H); if (x > 0.01 && y > 0.01) circ(cv, x, y, 3, 200); });
    return cv;
  }

  /* ======================= image helpers ======================= */

  function trimCutout(img) {
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, c = mk(w, h), x = c.getContext('2d');
    x.drawImage(img, 0, 0); var d = x.getImageData(0, 0, w, h).data, x0 = w, y0 = h, x1 = -1, y1 = -1, i, j;
    for (j = 0; j < h; j++) for (i = 0; i < w; i++) if (d[(j * w + i) * 4 + 3] > 24) { if (i < x0) x0 = i; if (i > x1) x1 = i; if (j < y0) y0 = j; if (j > y1) y1 = j; }
    if (x1 < 0) { x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1; }
    var m = Math.round(Math.max(x1 - x0, y1 - y0) * 0.04), sx = Math.max(0, x0 - m), sy = Math.max(0, y0 - m), sw = Math.min(w, x1 + m + 1) - sx, sh = Math.min(h, y1 + m + 1) - sy;
    var o = mk(sw, sh), ox = o.getContext('2d'); ox.fillStyle = '#fff'; ox.fillRect(0, 0, sw, sh); ox.drawImage(c, sx, sy, sw, sh, 0, 0, sw, sh);   /* flat-lay look: garment on white */
    return o;
  }
  function preResize(src) {   /* at most 864 on the long side, never enlarged */
    var w = src.width, h = src.height, k = Math.min(1, 864 / w, 864 / h);
    if (k === 1) return src;
    var c = mk(Math.max(1, Math.floor(w * k)), Math.max(1, Math.floor(h * k))), x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(src, 0, 0, c.width, c.height); return c;
  }
  function fitPad(src, nearest) {
    var w = src.width, h = src.height, k = Math.min(CW / w, CH / h), nw = Math.max(1, Math.floor(k * w)), nh = Math.max(1, Math.floor(k * h));
    var l = Math.floor((CW - nw) / 2), t = Math.floor((CH - nh) / 2), c = mk(CW, CH), x = c.getContext('2d');
    x.fillStyle = '#000'; x.fillRect(0, 0, CW, CH); x.imageSmoothingEnabled = !nearest; x.imageSmoothingQuality = 'high'; x.drawImage(src, 0, 0, w, h, l, t, nw, nh);
    return { canvas: c, l: l, t: t, w: nw, h: nh };
  }
  function toTensorData(c) {      /* RGB canvas -> [3,H,W] in -1..1 */
    var d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, n = c.width * c.height, f = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) { f[i] = d[i * 4] / 127.5 - 1; f[n + i] = d[i * 4 + 1] / 127.5 - 1; f[2 * n + i] = d[i * 4 + 2] / 127.5 - 1; }
    return f;
  }
  function grayToCanvas(buf, W, H) {
    var c = mk(W, H), x = c.getContext('2d'), id = x.createImageData(W, H);
    for (var i = 0; i < W * H; i++) { id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = buf[i]; id.data[i * 4 + 3] = 255; }
    x.putImageData(id, 0, 0); return c;
  }
  function grayTensorData(c) {
    var d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, n = c.width * c.height, f = new Float32Array(n);
    for (var i = 0; i < n; i++) f[i] = d[i * 4] / 127.5 - 1; return f;
  }

  /* ======================= model files ======================= */

  function urlFor(f) { return new URL(f, base).href; }
  function probe() {
    if (man) return Promise.resolve(state);
    var custom = null; try { custom = localStorage.getItem('pp_fashn_base') || (/[?&]fashn=([^&]+)/.exec(location.search) || [])[1]; } catch (e) { /* ignore */ }
    var cands = [custom && decodeURIComponent(custom), new URL('models/fashn/', location.href).href, DEFAULT_BASE].filter(Boolean);
    function nxt(i) {
      if (i >= cands.length) { state = 'missing'; return state; }
      var b = cands[i].replace(/\/?$/, '/');
      return fetch(b + 'manifest.json', { cache: 'no-store' }).then(function (r) { if (!r.ok) throw 0; return r.json(); })
        .then(function (j) { if (!j || j.type !== 'fashn-vton' || !j.model) throw 0; man = j; base = b; state = 'ready'; return state; })
        .catch(function () { return nxt(i + 1); });
    }
    return nxt(0);
  }

  function eps(ort) { return navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']; }
  function mkSess(ort, buf, label) {
    var u = new Uint8Array(buf), first = null;
    function w() { return ort.InferenceSession.create(u, { executionProviders: ['wasm'] }); }
    function bad(e) { throw fail('load', 'Could not start the ' + label + ' model. ' + (first ? 'WebGPU: ' + why(first) + ' | CPU: ' : '') + why(e)); }
    if (!navigator.gpu) return w().catch(bad);
    return ort.InferenceSession.create(u, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }).catch(function (e) { first = e; return w(); }).catch(bad);
  }

  /* ======================= pose ======================= */

  function letterbox(src, W, H) {    /* YOLOX input: BGR, 0..255, grey 114 padding */
    var r = Math.min(640 / H, 640 / W), nw = Math.trunc(W * r), nh = Math.trunc(H * r), c = mk(640, 640), x = c.getContext('2d');
    x.fillStyle = 'rgb(114,114,114)'; x.fillRect(0, 0, 640, 640); x.imageSmoothingQuality = 'medium'; x.drawImage(src, 0, 0, W, H, 0, 0, nw, nh);
    var d = x.getImageData(0, 0, 640, 640).data, f = new Float32Array(3 * 640 * 640), n = 640 * 640;
    for (var i = 0; i < n; i++) { f[i] = d[i * 4 + 2]; f[n + i] = d[i * 4 + 1]; f[2 * n + i] = d[i * 4]; }
    return { data: f, ratio: r };
  }
  function detect(ort, sd, src) {
    var W = src.width, H = src.height, lb = letterbox(src, W, H);
    var feeds = {}; feeds[sd.inputNames[0]] = new ort.Tensor('float32', lb.data, [1, 3, 640, 640]);
    return sd.run(feeds).then(function (out) {
      var boxes = yoloBoxes(out[sd.outputNames[0]].data, lb.ratio);
      return boxes.length ? boxes : [[0, 0, W, H]];
    });
  }
  function estimate(ort, sp, src, box) {
    var cs = boxToCS(box), k = 288 / cs.sw, c = mk(288, 384), x = c.getContext('2d');
    x.setTransform(k, 0, 0, k, 144 - k * cs.cx, 192 - k * cs.cy); x.imageSmoothingQuality = 'medium'; x.drawImage(src, 0, 0); x.setTransform(1, 0, 0, 1, 0, 0);
    var d = x.getImageData(0, 0, 288, 384).data, n = 288 * 384, f = new Float32Array(3 * n), mean = [123.675, 116.28, 103.53], std = [58.395, 57.12, 57.375];
    for (var i = 0; i < n; i++) {      /* the original feeds BGR with these constants in this order */
      f[i] = (d[i * 4 + 2] - mean[0]) / std[0]; f[n + i] = (d[i * 4 + 1] - mean[1]) / std[1]; f[2 * n + i] = (d[i * 4] - mean[2]) / std[2];
    }
    var feeds = {}; feeds[sp.inputNames[0]] = new ort.Tensor('float32', f, [1, 3, 384, 288]);
    return sp.run(feeds).then(function (out) {
      var a = out[sp.outputNames[0]], b = out[sp.outputNames[1]];
      return decodeSimcc(a.data, b.data, a.dims[1], a.dims[2], b.dims[2], cs);
    });
  }
  function getPose(ort, sd, sp, src) {
    return detect(ort, sd, src).then(function (boxes) {
      return boxes.reduce(function (p, b) { return p.then(function (acc) { return estimate(ort, sp, src, b).then(function (kp) { acc.push(toOpenpose(kp)); return acc; }); }); }, Promise.resolve([]));
    }).then(function (people) { return poseRecord(bestPerson(people), src.width, src.height); });
  }

  /* ======================= the model ======================= */

  function loadModel(ort, prog) {
    if (sess) return Promise.resolve(sess);
    if (sessP) return sessP;
    var shards = man.shards || [], files = [];
    sessP = shards.reduce(function (p, name, i) {
      return p.then(function () {
        return M.gen._get(urlFor(name), urlFor(name) + '#' + (man.version || '1'), prog, 'Downloading try-on model (' + (i + 1) + '/' + shards.length + ')').then(function (b) { files.push({ path: name, data: new Uint8Array(b) }); });
      });
    }, Promise.resolve()).then(function () {
      return M.gen._get(urlFor(man.model), urlFor(man.model) + '#' + (man.version || '1'), null, 'model');
    }).then(function (g) {
      prog('Starting the try-on model…', null);
      return ort.InferenceSession.create(new Uint8Array(g), { executionProviders: man.fp16 === false ? (navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']) : ['webgpu'], externalData: files, graphOptimizationLevel: 'all' });
    }).then(function (s) { files = null; sess = s; return s; }).catch(function (e) {
      sessP = null; files = null; throw e && e.code ? e : fail('load', 'Could not start the try-on model. ' + why(e));
    });
    return sessP;
  }

  function sample(ort, s, T, steps, guidance, seed, prog, label) {
    var n = 3 * CH * CW, x = M.gen._gauss(n, seed), ts = schedule(steps, man.timeMu || 1.5), shp = [1, 3, CH, CW], i = 0, t0 = Date.now();
    var zero = new Float32Array(n), zeroP = new Float32Array(CH * CW);
    var catC = new ort.Tensor('int64', BigInt64Array.from([BigInt(T.cat)]), [1]), catU = new ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
    var tc = { ca: new ort.Tensor('float32', T.ca, shp), g: new ort.Tensor('float32', T.garment, shp), p: new ort.Tensor('float32', T.pose, [1, 1, CH, CW]), gp: new ort.Tensor('float32', T.gpose, [1, 1, CH, CW]) };
    var tu = { ca: new ort.Tensor('float32', zero, shp), g: new ort.Tensor('float32', zero, shp), p: new ort.Tensor('float32', zeroP, [1, 1, CH, CW]), gp: new ort.Tensor('float32', zeroP, [1, 1, CH, CW]) };
    function pass(cond, t) {
      var I = man.inputs, f = {}, c = cond ? tc : tu;
      f[I[0]] = new ort.Tensor('float32', x, shp); f[I[1]] = new ort.Tensor('float32', new Float32Array([t]), [1]);
      f[I[2]] = c.ca; f[I[3]] = c.g; f[I[4]] = c.p; f[I[5]] = c.gp; f[I[6]] = cond ? catC : catU;
      return s.run(f).then(function (o) { return o[man.output || 'v'].data; });
    }
    function eta() { if (!i) return ''; var per = (Date.now() - t0) / i, left = Math.round(per * (steps - i) / 1000), m = Math.floor(left / 60); return ' · about ' + (m ? m + ' min ' : '') + (left % 60) + ' s left'; }
    function next() {
      if (i >= steps) return Promise.resolve();
      prog(label + 'step ' + (i + 1) + ' of ' + steps + eta(), i / steps);
      var t = ts[i], dt = ts[i + 1] - t, last = i >= steps - 1;
      return tick().then(function () { return pass(true, t); }).then(function (vc) {
        if (last) return vc;
        return pass(false, t).then(function (vu) { var v = new Float32Array(n); for (var j = 0; j < n; j++) v[j] = vu[j] + guidance * (vc[j] - vu[j]); return v; });
      }).then(function (v) { for (var j = 0; j < n; j++) x[j] += dt * v[j]; i++; return next(); });
    }
    return next().then(function () { return x; });
  }

  function tensorToCanvas(x) {
    var c = mk(CW, CH), cx = c.getContext('2d'), id = cx.createImageData(CW, CH), n = CW * CH;
    for (var i = 0; i < n; i++) {
      id.data[i * 4] = clamp((x[i] + 1) * 127.5, 0, 255); id.data[i * 4 + 1] = clamp((x[n + i] + 1) * 127.5, 0, 255); id.data[i * 4 + 2] = clamp((x[2 * n + i] + 1) * 127.5, 0, 255); id.data[i * 4 + 3] = 255;
    }
    cx.putImageData(id, 0, 0); return c;
  }

  /* ======================= run ======================= */

  var CAT = { top: 1, outer: 1, bottom: 2, dress: 3 }, ORDER = ['dress', 'top', 'outer', 'bottom'];

  function run(o) {
    if (G.__ppTestPose) o._pose = EMPTY_POSE();   /* test hook: skip the pose models */
    var prog = o.onProgress || function () { }, steps = o.steps || 20, base0 = o.base, bw = base0.width, bh = base0.height, ort;
    var garments = ORDER.map(function (s) { return o.layers.filter(function (L) { return L.slot === s; }); }).reduce(function (a, b) { return a.concat(b); }, []);
    var extras = o.layers.filter(function (L) { return !CAT[L.slot]; });
    if (!garments.length) return Promise.reject(fail('empty', 'Pick a top, bottoms or a dress first. Shoes, hats and glasses are added on top afterwards.'));
    var win, cropC, pose, pw, ph;
    return probe().then(function (st) {
      if (st !== 'ready') throw fail('no-model');
      CW = man.width || 576; CH = man.height || 864;
      if (man.fp16 !== false && !navigator.gpu) throw fail('nogpu', 'Realistic try-on needs a browser with WebGPU (recent Chrome or Edge on a laptop with a graphics chip).');
      prog('Starting the on-device engine…', null); return M.gen._ort();
    }).then(function (ortLib) {
      ort = ortLib; ort.env.wasm.wasmPaths = new URL('vendor/ort/', location.href).href; ort.env.wasm.numThreads = self.crossOriginIsolated ? 4 : 1;
      if (o._pose) {
        win = { x: 0, y: 0, w: bw, h: bh }; cropC = base0; var sm = preResize(cropC); pw = sm.width; ph = sm.height; pose = o._pose; return null;
      }
      var get = function (f, l) { return M.gen._get(urlFor(f), urlFor(f) + '#pose', prog, l); };
      return get('yolox_l.onnx', 'Downloading body finder').then(function (a) { return get('dw-ll_ucoco_384.onnx', 'Downloading pose model').then(function (b) { return [a, b]; }); }).then(function (bufs) {
        prog('Finding your pose…', null);
        return Promise.all([mkSess(ort, bufs[0], 'body finder'), mkSess(ort, bufs[1], 'pose')]).then(function (ss) {
          return tick().then(function () { return detect(ort, ss[0], base0); }).then(function (boxes) {
            var b = boxes.slice().sort(function (p, q) { return (q[2] - q[0]) * (q[3] - q[1]) - (p[2] - p[0]) * (p[3] - p[1]); })[0];
            var cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, bwid = b[2] - b[0], bhei = b[3] - b[1];
            var h = bhei * 1.2, w = h * CW / CH; if (bwid * 1.25 > w) { w = bwid * 1.25; h = w * CH / CW; }
            var s = Math.min(1, bw / w, bh / h); w *= s; h *= s;
            win = { x: Math.round(clamp(cx - w / 2, 0, bw - w)), y: Math.round(clamp(cy - h / 2, 0, bh - h)), w: Math.round(w), h: Math.round(h) };
            cropC = mk(win.w, win.h); cropC.getContext('2d').drawImage(base0, win.x, win.y, win.w, win.h, 0, 0, win.w, win.h);
            var small = preResize(cropC); pw = small.width; ph = small.height;
            return getPose(ort, ss[0], ss[1], small).then(function (p) { pose = p; });
          }).then(function () { return Promise.all(ss.map(function (x) { return x.release && x.release(); })); });
        });
      });
    }).then(function () {
      return loadModel(ort, prog);
    }).then(function (s) {
      var cur = cropC, small, gi = 0;
      var poseTensor = grayTensorData(fitPad(grayToCanvas(drawPoseGray(pose, pw, ph), pw, ph), true).canvas);
      var gpose = new Float32Array(CH * CW).fill(-1);
      function one() {
        if (gi >= garments.length) return Promise.resolve(cur);
        var L = garments[gi], label = garments.length > 1 ? 'Garment ' + (gi + 1) + ' of ' + garments.length + ' · ' : '';
        var pc = fitPad(preResize(cur), false), gc = fitPad(preResize(trimCutout(L.img)), false);
        var T = { ca: toTensorData(pc.canvas), garment: toTensorData(gc.canvas), pose: poseTensor, gpose: gpose, cat: CAT[L.slot] };
        return sample(ort, s, T, steps, 1.5, 42 + gi, prog, label).then(function (x) {
          prog('Finishing…', null);
          var res = tensorToCanvas(x), out = mk(win.w, win.h), ox = out.getContext('2d'); ox.imageSmoothingQuality = 'high';
          ox.drawImage(res, pc.l, pc.t, pc.w, pc.h, 0, 0, win.w, win.h);
          cur = out; gi++; return one();
        });
      }
      return one();
    }).then(function (crop) {
      var fin = mk(bw, bh), fx = fin.getContext('2d'); fx.drawImage(base0, 0, 0);
      var f = Math.max(6, Math.round(Math.min(win.w, win.h) * 0.04)), id = crop.getContext('2d').getImageData(0, 0, win.w, win.h), bd = fx.getImageData(win.x, win.y, win.w, win.h), d = id.data, b = bd.data;
      var offL = win.x > 0, offR = win.x + win.w < bw, offT = win.y > 0, offB = win.y + win.h < bh;
      for (var y = 0; y < win.h; y++) for (var x = 0; x < win.w; x++) {
        var a = 1;
        if (offL) a = Math.min(a, x / f); if (offR) a = Math.min(a, (win.w - 1 - x) / f); if (offT) a = Math.min(a, y / f); if (offB) a = Math.min(a, (win.h - 1 - y) / f);
        a = clamp(a, 0, 1); var j = (y * win.w + x) * 4;
        b[j] = b[j] * (1 - a) + d[j] * a; b[j + 1] = b[j + 1] * (1 - a) + d[j + 1] * a; b[j + 2] = b[j + 2] * (1 - a) + d[j + 2] * a;
      }
      fx.putImageData(bd, win.x, win.y);
      extras.forEach(function (L) { M.gen._drawL(fx, L, 0); });
      return fin;
    });
  }

  M.fashn = { probe: probe, run: run, state: function () { return state; },
    _t: { schedule: schedule, nms: nms, yoloBoxes: yoloBoxes, boxToCS: boxToCS, decodeSimcc: decodeSimcc, toOpenpose: toOpenpose, bestPerson: bestPerson, poseRecord: poseRecord, drawPoseGray: drawPoseGray, EMPTY_POSE: EMPTY_POSE } };
})();
