/* PhotoPerfect: app logic. All AI and all data stay on this device. */
(function () {
  'use strict';
  var M = window.M;
  var $ = function (id) { return document.getElementById(id); };
  var PMAX = 1400, GMAX = 720;
  var SLOTS = [
    { id: 'top', t: 'Tops' }, { id: 'bottom', t: 'Bottoms' }, { id: 'outer', t: 'Outerwear' }, { id: 'dress', t: 'Dresses' },
    { id: 'shoes', t: 'Shoes' }, { id: 'hat', t: 'Hats' }, { id: 'glasses', t: 'Glasses' }
  ];
  var ORDER = { shoes: 0, bottom: 1, dress: 1, top: 2, outer: 3, glasses: 4, hat: 5 };
  var DEF = {
    top: { sf: 0.74, sy: 0.12, hem: 0.12 }, outer: { sf: 0.70, sy: 0.12, hem: 0.28 },
    bottom: { hf: 0.72, wo: 0.10, hemLeg: 1.0 }, dress: { sf: 0.62, sy: 0.04, hemLeg: 0.55 },
    shoes: { sp: 0.5 }, hat: { hf: 0.8, by: 0.85 }, glasses: { ef: 0.44, ey: 0.5 }
  };
  var CHECK = '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
  var COARSE = window.matchMedia && matchMedia('(pointer:coarse)').matches;

  var cv = $('cv'), ctx = cv.getContext('2d'), gd = $('gd'), gctx = gd.getContext('2d'), wrap = $('canvases');
  var base = document.createElement('canvas'), bctx = base.getContext('2d');
  var hasImg = false, body = null, isMannequin = false, layers = [], sel = null, uid = 0, showOrig = false, token = 0;
  var AI = /[?&]ai=1/.test(location.search), LIGHT = /[?&]light=1/.test(location.search);
  var mode = 'overlay', genImg = null, genBusy = false;
  var hist = [], hi = -1, pointers = {}, op = null, pinch = null, userItems = [], toastT = 0, aiT = 0;

  /* ---------- tiny helpers ---------- */
  function el(tag, cls) { var e = document.createElement(tag); if (cls) e.className = cls; return e; }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function normRot(r) { while (r > 180) r -= 360; while (r < -180) r += 360; return r; }
  function haptic() { try { if (navigator.vibrate) navigator.vibrate(8); } catch (e) { /* ignore */ } }
  function toast(m) { var t = $('toast'), long = m.length > 90; t.textContent = m; t.style.borderRadius = long ? '18px' : ''; t.style.userSelect = 'text'; t.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(function () { t.classList.remove('on'); }, long ? 15000 : 3600); }
  function ai(kind, text, fadeMs) {
    var c = $('ai'); clearTimeout(aiT); c.className = 'chip ' + kind; c.querySelector('span').textContent = text;
    if (fadeMs) aiT = setTimeout(function () { c.classList.add('fade'); }, fadeMs);
  }

  /* ---------- on-device AI status ---------- */
  M.pose.onState(function (s) {
    if (s === 'loading') ai('load', 'Loading on-device AI…');
    else if (s === 'ready') { ai('ok', 'On-device AI ready', 2500); refreshMenu(); }
    else if (s === 'failed') { ai('off', 'AI unavailable. You can still place items by hand.'); refreshMenu(); }
  });

  /* ---------- photo / mannequin ---------- */
  function setBase(w, h, draw) { base.width = cv.width = gd.width = w; base.height = cv.height = gd.height = h; draw(bctx); }
  function startSession() {
    hasImg = true; layers = []; sel = null; hist = []; hi = -1;
    $('empty').hidden = true; wrap.style.display = 'block'; $('swap').hidden = false;
    ['save', 'cmp'].forEach(function (i) { $(i).disabled = false; });
    commit(); refreshWorn(); fitCanvas(); render();
  }
  function loadPhoto(file) {
    if (!file || !/^image\//.test(file.type || 'image/')) { toast('That does not look like an image.'); return; }
    var url = URL.createObjectURL(file), im = new Image();
    im.onload = function () {
      var s = Math.min(1, PMAX / Math.max(im.naturalWidth, im.naturalHeight));
      setBase(Math.round(im.naturalWidth * s), Math.round(im.naturalHeight * s), function (c) { c.drawImage(im, 0, 0, base.width, base.height); });
      URL.revokeObjectURL(url);
      var keep = layers.slice();
      isMannequin = false; body = null;
      if (!hasImg) startSession(); else { fitCanvas(); }
      keep.forEach(function (L) { L.touched = false; });
      analyze();
    };
    im.onerror = function () { toast('Could not read that photo.'); };
    im.src = url;
  }
  function analyze() {
    var my = ++token;
    ai('load', 'Finding your body…');
    M.pose.detect(base).then(function (lm) {
      if (my !== token) return;
      body = lm ? M.pose.fromLandmarks(lm, base.width, base.height) : null;
      if (!body) {
        body = M.pose.approx(base.width, base.height);
        ai('off', 'No clear body found. Placing by hand.', 4000);
        toast('Could not find a clear full body, so items start centred. Drag to adjust.');
      } else ai('ok', body.hasAnk ? 'Full body found' : body.hasHips ? 'Body found (to the hips)' : 'Upper body found', 3000);
      layers.forEach(function (L) { if (!L.touched) fit(L); });
      render();
    }).catch(function () {
      if (my !== token) return;
      body = M.pose.approx(base.width, base.height);
      ai('off', 'AI unavailable. Placing by hand.', 4000);
      layers.forEach(function (L) { if (!L.touched) fit(L); });
      render();
    });
  }
  function useMannequin() {
    ++token;
    setBase(800, 1700, function (c) {
      var g = c.createLinearGradient(0, 0, 0, 1700); g.addColorStop(0, '#f1f4f8'); g.addColorStop(1, '#d3dbe4');
      c.fillStyle = g; c.fillRect(0, 0, 800, 1700);
      c.fillStyle = 'rgba(20,35,50,.18)'; c.beginPath(); c.ellipse(400, 1655, 240, 22, 0, 0, 7); c.fill();
      var bd = c.createLinearGradient(160, 0, 640, 0); bd.addColorStop(0, '#8496ab'); bd.addColorStop(0.5, '#c4cfdb'); bd.addColorStop(1, '#7d8fa4');
      c.fillStyle = bd; c.strokeStyle = bd; c.lineCap = 'round'; c.lineWidth = 74;
      c.beginPath(); c.moveTo(222, 430); c.bezierCurveTo(190, 580, 180, 740, 170, 900); c.stroke();
      c.beginPath(); c.moveTo(578, 430); c.bezierCurveTo(610, 580, 620, 740, 630, 900); c.stroke();
      function leg() { c.beginPath(); c.moveTo(250, 880); c.lineTo(398, 880); c.bezierCurveTo(396, 1100, 392, 1400, 386, 1640); c.lineTo(300, 1640); c.bezierCurveTo(296, 1400, 252, 1100, 250, 880); c.closePath(); c.fill(); }
      leg(); c.save(); c.translate(800, 0); c.scale(-1, 1); leg(); c.restore();
      c.beginPath(); c.ellipse(340, 1636, 64, 18, 0, 0, 7); c.fill(); c.beginPath(); c.ellipse(460, 1636, 64, 18, 0, 0, 7); c.fill();
      c.fillRect(366, 250, 68, 100);
      c.beginPath(); c.moveTo(400, 318); c.bezierCurveTo(340, 318, 262, 330, 214, 378); c.bezierCurveTo(200, 440, 232, 560, 268, 690);
      c.bezierCurveTo(262, 760, 246, 820, 238, 905); c.lineTo(562, 905); c.bezierCurveTo(554, 820, 538, 760, 532, 690);
      c.bezierCurveTo(568, 560, 600, 440, 586, 378); c.bezierCurveTo(538, 330, 460, 318, 400, 318); c.closePath(); c.fill();
      c.beginPath(); c.ellipse(400, 157, 82, 106, 0, 0, 7); c.fill();
    });
    var first = !hasImg; isMannequin = true; body = M.pose.mannequin();
    if (first) startSession(); else { fitCanvas(); }
    layers.forEach(function (L) { L.touched = false; fit(L); });
    ai('ok', 'Mannequin', 2500); render(); toast('Mannequin ready. Tap any piece below.');
  }

  /* ---------- garments: cutout, source, wear ---------- */
  function hasAlphaPx(c) {
    var d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, n = 0;
    for (var i = 3; i < d.length; i += 4) if (d[i] < 250) n++;
    return n > c.width * c.height * 0.02;
  }
  function crop(c) {
    var w = c.width, h = c.height, d = c.getContext('2d').getImageData(0, 0, w, h).data, x0 = w, y0 = h, x1 = -1, y1 = -1, x, y;
    for (y = 0; y < h; y++) for (x = 0; x < w; x++) if (d[(y * w + x) * 4 + 3] > 8) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return c;
    var o = document.createElement('canvas'); o.width = x1 - x0 + 1; o.height = y1 - y0 + 1;
    o.getContext('2d').drawImage(c, x0, y0, o.width, o.height, 0, 0, o.width, o.height); return o;
  }
  /* Classic cutout for photos on a plain background: flood-fill from the border. Runs on the device, no AI download. */
  function process(L) {
    var s = L.src, w = s.width, h = s.height;
    if (!L.hasAlpha && !L.bg) { L.img = s; return; }
    var im = s.getContext('2d').getImageData(0, 0, w, h), d = im.data, i, x, y;
    if (!L.hasAlpha) {
      var r = 0, g = 0, b = 0, n = 0, sm = function (px, py) { var k = (py * w + px) * 4; r += d[k]; g += d[k + 1]; b += d[k + 2]; n++; };
      for (x = 0; x < w; x += 2) { sm(x, 0); sm(x, h - 1); }
      for (y = 0; y < h; y += 2) { sm(0, y); sm(w - 1, y); }
      r /= n; g /= n; b /= n;
      var tol = L.tol * 2.4, t2 = tol * tol, m = new Uint8Array(w * h), st = [];
      var near = function (k) { var a = d[k * 4] - r, bb = d[k * 4 + 1] - g, c = d[k * 4 + 2] - b; return a * a + bb * bb + c * c < t2; };
      var seed = function (k) { if (!m[k] && near(k)) { m[k] = 1; st.push(k); } };
      for (x = 0; x < w; x++) { seed(x); seed((h - 1) * w + x); }
      for (y = 0; y < h; y++) { seed(y * w); seed(y * w + w - 1); }
      while (st.length) {
        var k = st.pop(), kx = k % w, ky = (k / w) | 0;
        if (kx > 0) seed(k - 1); if (kx < w - 1) seed(k + 1); if (ky > 0) seed(k - w); if (ky < h - 1) seed(k + w);
      }
      for (i = 0; i < w * h; i++) if (m[i]) d[i * 4 + 3] = 0;
      for (y = 1; y < h - 1; y++) for (x = 1; x < w - 1; x++) { i = y * w + x; if (!m[i] && (m[i - 1] || m[i + 1] || m[i - w] || m[i + w])) d[i * 4 + 3] = Math.min(d[i * 4 + 3], 140); }
    }
    var out = document.createElement('canvas'); out.width = w; out.height = h; out.getContext('2d').putImageData(im, 0, 0);
    L.img = crop(out);
  }
  function blobToCanvas(blob) {
    return new Promise(function (res, rej) {
      var url = URL.createObjectURL(blob), im = new Image();
      im.onload = function () { var c = document.createElement('canvas'); c.width = im.naturalWidth; c.height = im.naturalHeight; c.getContext('2d').drawImage(im, 0, 0); URL.revokeObjectURL(url); res(c); };
      im.onerror = function () { URL.revokeObjectURL(url); rej(new Error('decode')); };
      im.src = url;
    });
  }
  function getSource(item) {
    if (item.canvas) return Promise.resolve(item.canvas);
    var p = blobToCanvas(item.rec.src);
    return p.then(function (c) { item.canvas = c; return c; });
  }
  var itemsById = {};

  function wear(item) {
    if (!hasImg) { toast('Add your photo first, or try the mannequin.'); [].forEach.call(document.querySelectorAll('#empty .btn'), function (b) { b.classList.remove('pulse'); void b.offsetWidth; b.classList.add('pulse'); }); return; }
    var cur = layers.filter(function (l) { return l.itemId === item.id; })[0];
    if (cur) { removeLayer(cur); return; }
    getSource(item).then(function (src) {
      var L = {
        id: ++uid, itemId: item.id, slot: item.slot, name: item.name, src: src, img: null, hasAlpha: !!item.hasAlpha,
        bg: item.bg !== false, tol: item.tol || 40, meta: item.meta || DEF[item.slot], user: !!item.user,
        op: 1, flip: false, scale: 1, rot: 0, hk: 1, touched: false, hidden: false, x: 0, y: 0, w0: 100
      };
      process(L);
      var drop = L.slot === 'dress' ? ['dress', 'top', 'bottom'] : (L.slot === 'top' || L.slot === 'bottom') ? ['dress', L.slot] : [L.slot];
      layers = layers.filter(function (l) { return drop.indexOf(l.slot) < 0; });
      fit(L); layers.push(L); layers.sort(function (a, b) { return ORDER[a.slot] - ORDER[b.slot] || a.id - b.id; });
      sel = L; commit(); refreshWorn(); render(); haptic();
    }).catch(function () { toast('Could not load that item.'); });
  }
  function removeLayer(L) {
    layers = layers.filter(function (q) { return q !== L; });
    if (sel === L) sel = null;
    commit(); refreshWorn(); render();
  }

  /* ---------- fitting clothes to the body ---------- */
  function fit(L) {
    var B = body || M.pose.approx(base.width, base.height), m = L.meta || DEF[L.slot], s = L.slot;
    var ar = L.img.height / L.img.width, w, h, hn, hk = 1, cx, cy, rot = 0;
    if (s === 'top' || s === 'outer' || s === 'dress') {
      w = B.shDist / m.sf; hn = w * ar;
      var hemY = s === 'dress' ? B.hipMid.y + m.hemLeg * B.leg : B.hipMid.y + m.hem * B.torso;
      hk = clamp(((hemY - B.shMid.y) / (1 - m.sy)) / hn, 0.75, 1.4); h = hn * hk;
      cx = (B.shMid.x + B.hipMid.x) / 2; cy = B.shMid.y - m.sy * h + h / 2; rot = B.shAng;
    } else if (s === 'bottom') {
      w = B.hipDist / m.hf; hn = w * ar;
      var topY = B.hipMid.y - m.wo * B.torso, hemB = B.hipMid.y + m.hemLeg * B.leg;
      hk = clamp((hemB - topY) / hn, 0.7, 1.45); h = hn * hk;
      cx = B.hipMid.x; cy = topY + h / 2; rot = B.hipAng;
    } else if (s === 'shoes') {
      w = Math.max(B.ankDist / m.sp, B.shDist * 0.6); h = w * ar; cx = B.ankMid.x; cy = B.footY - h * 0.45;
    } else if (s === 'hat') {
      w = (B.headW * 1.12) / m.hf; h = w * ar; var band = B.eyeMid.y - B.eyeDist * 0.8;
      cx = B.eyeMid.x; cy = band - m.by * h + h / 2; rot = B.eyeAng;
    } else {
      w = B.eyeDist / m.ef; h = w * ar; cx = B.eyeMid.x; cy = B.eyeMid.y + (0.5 - m.ey) * h; rot = B.eyeAng;
    }
    L.w0 = w; L.hk = hk; L.x = cx; L.y = cy; L.rot = Math.abs(rot) < 1.2 ? 0 : rot; L.scale = 1;
  }

  /* ---------- drawing ---------- */
  function lsize(L) { var w = L.w0 * L.scale; return { w: w, h: w * (L.img.height / L.img.width) * L.hk }; }
  function drawLayer(c, L, mul) {
    var s = lsize(L);
    c.save(); c.translate(L.x, L.y); c.rotate(L.rot * Math.PI / 180); if (L.flip) c.scale(-1, 1);
    c.globalAlpha = L.op * (mul == null ? 1 : mul); c.shadowColor = 'rgba(0,0,0,.30)'; c.shadowBlur = Math.max(4, s.w * 0.02); c.shadowOffsetY = s.w * 0.006;
    c.drawImage(L.img, -s.w / 2, -s.h / 2, s.w, s.h); c.restore();
  }
  function kScale() { var r = cv.getBoundingClientRect(); return r.width ? cv.width / r.width : 1; }
  function w2l(L, lx, ly) { var a = L.rot * Math.PI / 180; return { x: L.x + lx * Math.cos(a) - ly * Math.sin(a), y: L.y + lx * Math.sin(a) + ly * Math.cos(a) }; }
  function handles(L, k) {
    var s = lsize(L), h = s.h / 2, w = s.w / 2;
    L._hr = Math.max(5 * k, Math.min(8 * k, 0.16 * Math.min(s.w, s.h)));
    return { corners: [w2l(L, -w, -h), w2l(L, w, -h), w2l(L, w, h), w2l(L, -w, h)], rot: w2l(L, 0, -h - 40 * k), top: w2l(L, 0, -h) };
  }
  function render() {
    if (!hasImg) return;
    ctx.clearRect(0, 0, cv.width, cv.height); ctx.drawImage(base, 0, 0);
    var showGen = mode === 'generate' && genImg && !showOrig;
    if (showGen) ctx.drawImage(genImg, 0, 0);
    else if (!showOrig) layers.forEach(function (L) { if (!L.hidden) drawLayer(ctx, L, mode === 'generate' ? 0.6 : 1); });
    drawGuides(); toolsUI(); genUI();
  }
  function drawGuides() {
    gctx.clearRect(0, 0, gd.width, gd.height);
    if (!sel || showOrig || op || pinch || (mode === 'generate' && genImg)) return;
    var k = kScale(), s = lsize(sel), lw = 1.8 * k, H = handles(sel, k);
    gctx.save(); gctx.translate(sel.x, sel.y); gctx.rotate(sel.rot * Math.PI / 180);
    gctx.setLineDash([7 * k, 5 * k]); gctx.lineWidth = lw; gctx.strokeStyle = '#3e91ff'; gctx.strokeRect(-s.w / 2, -s.h / 2, s.w, s.h); gctx.restore();
    gctx.lineWidth = lw; gctx.strokeStyle = '#3e91ff'; gctx.setLineDash([]);
    gctx.beginPath(); gctx.moveTo(H.top.x, H.top.y); gctx.lineTo(H.rot.x, H.rot.y); gctx.stroke();
    gctx.fillStyle = '#fff';
    H.corners.forEach(function (q) { gctx.beginPath(); gctx.arc(q.x, q.y, sel._hr, 0, 7); gctx.fill(); gctx.stroke(); });
    gctx.fillStyle = '#3e91ff'; gctx.beginPath(); gctx.arc(H.rot.x, H.rot.y, sel._hr * 1.2, 0, 7); gctx.fill();
    gctx.strokeStyle = '#04201c'; gctx.lineWidth = 2 * k; gctx.beginPath(); gctx.arc(H.rot.x, H.rot.y, sel._hr * 0.5, Math.PI * 0.2, Math.PI * 1.7); gctx.stroke();
  }
  function toolsUI() { $('tools').hidden = !(sel && hasImg && !showOrig && !(mode === 'generate' && genImg)); }
  function fitCanvas() {
    if (!hasImg) return;
    var r = $('stage').getBoundingClientRect(), aw = r.width - 16, ah = r.height - 48 - 8;
    if (aw < 40 || ah < 40) return;
    var s = Math.min(aw / cv.width, ah / cv.height);
    wrap.style.width = Math.round(cv.width * s) + 'px'; wrap.style.height = Math.round(cv.height * s) + 'px';
    wrap.style.top = 'calc(50% + 20px)';
    drawGuides();
  }
  if (window.ResizeObserver) new ResizeObserver(fitCanvas).observe($('stage')); else window.addEventListener('resize', fitCanvas);

  /* ---------- undo / redo ---------- */
  function snap() {
    return { sel: sel ? sel.id : null, items: layers.map(function (L) { return { L: L, x: L.x, y: L.y, scale: L.scale, rot: L.rot, op: L.op, flip: L.flip, bg: L.bg, tol: L.tol, w0: L.w0, hk: L.hk, touched: L.touched }; }) };
  }
  function commit() { genImg = null; hist.length = hi + 1; hist.push(snap()); if (hist.length > 80) hist.shift(); hi = hist.length - 1; histUI(); }
  function restore(s) {
    layers = s.items.map(function (it) {
      var L = it.L, re = (L.bg !== it.bg || L.tol !== it.tol);
      L.x = it.x; L.y = it.y; L.scale = it.scale; L.rot = it.rot; L.op = it.op; L.flip = it.flip; L.bg = it.bg; L.tol = it.tol; L.w0 = it.w0; L.hk = it.hk; L.touched = it.touched;
      if (re) process(L); return L;
    });
    sel = null; layers.forEach(function (L) { if (L.id === s.sel) sel = L; }); genImg = null;
    refreshWorn(); render();
  }
  function undo() { if (hi > 0) { hi--; restore(hist[hi]); histUI(); } }
  function redo() { if (hi < hist.length - 1) { hi++; restore(hist[hi]); histUI(); } }
  function histUI() { $('undo').disabled = hi <= 0; $('redo').disabled = hi >= hist.length - 1; }
  $('undo').addEventListener('click', undo); $('redo').addEventListener('click', redo);

  /* ---------- touch / mouse gestures on the photo ---------- */
  function pt(e) { var r = cv.getBoundingClientRect(); return { x: (e.clientX - r.left) * cv.width / r.width, y: (e.clientY - r.top) * cv.height / r.height }; }
  function hit(L, p) {
    if (L.hidden) return false;
    var s = lsize(L), a = -L.rot * Math.PI / 180, dx = p.x - L.x, dy = p.y - L.y;
    var lx = dx * Math.cos(a) - dy * Math.sin(a), ly = dx * Math.sin(a) + dy * Math.cos(a);
    if (L.flip) lx = -lx;
    if (Math.abs(lx) > s.w / 2 || Math.abs(ly) > s.h / 2) return false;
    try {
      var ix = clamp((lx + s.w / 2) / s.w * L.img.width, 0, L.img.width - 1), iy = clamp((ly + s.h / 2) / s.h * L.img.height, 0, L.img.height - 1);
      return L.img.getContext('2d').getImageData(ix | 0, iy | 0, 1, 1).data[3] > 12;
    } catch (e) { return true; }
  }
  function handleHit(p, k) {
    if (!sel) return null;
    var H = handles(sel, k), sz = lsize(sel), r = Math.max(12 * k, Math.min((COARSE ? 28 : 16) * k, 0.3 * Math.min(sz.w, sz.h)));
    if (Math.hypot(p.x - H.rot.x, p.y - H.rot.y) < r) return 'rot';
    for (var i = 0; i < 4; i++) if (Math.hypot(p.x - H.corners[i].x, p.y - H.corners[i].y) < r) return 'scale';
    return null;
  }
  function nPtr() { return Object.keys(pointers).length; }
  function sync() { if (!$('dAdj').open || !sel) return; $('aScale').value = Math.round(sel.scale * 100); $('aRot').value = Math.round(sel.rot); $('aOp').value = Math.round(sel.op * 100); outs(); }

  cv.addEventListener('pointerdown', function (e) {
    if (!hasImg || (mode === 'generate' && genImg)) return;
    var p = pt(e); pointers[e.pointerId] = p; try { cv.setPointerCapture(e.pointerId); } catch (x) { /* ignore */ }
    if (nPtr() === 2 && sel) {
      var ks = Object.keys(pointers), a = pointers[ks[0]], b = pointers[ks[1]];
      pinch = { d0: Math.hypot(b.x - a.x, b.y - a.y) || 1, a0: Math.atan2(b.y - a.y, b.x - a.x), s0: sel.scale, r0: sel.rot, m0: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, x0: sel.x, y0: sel.y, moved: false };
      op = null; return;
    }
    if (nPtr() > 2) return;
    var k = kScale(), hh = handleHit(p, k);
    if (hh === 'scale') { op = { t: 'scale', d0: Math.hypot(p.x - sel.x, p.y - sel.y) || 1, s0: sel.scale, moved: false }; return; }
    if (hh === 'rot') { op = { t: 'rot', moved: false }; return; }
    var h = null; for (var i = layers.length - 1; i >= 0; i--) if (hit(layers[i], p)) { h = layers[i]; break; }
    if (h) { sel = h; op = { t: 'move', dx: h.x - p.x, dy: h.y - p.y, moved: false }; render(); }
    else op = { t: 'none', moved: false, sx: p.x, sy: p.y };
  });
  cv.addEventListener('pointermove', function (e) {
    var p = pt(e); if (pointers[e.pointerId]) pointers[e.pointerId] = p;
    if (pinch && sel && nPtr() === 2) {
      var ks = Object.keys(pointers), a = pointers[ks[0]], b = pointers[ks[1]], d = Math.hypot(b.x - a.x, b.y - a.y) || 1, an = Math.atan2(b.y - a.y, b.x - a.x);
      sel.scale = clamp(pinch.s0 * d / pinch.d0, 0.1, 4); sel.rot = normRot(pinch.r0 + (an - pinch.a0) * 180 / Math.PI);
      sel.x = pinch.x0 + ((a.x + b.x) / 2 - pinch.m0.x); sel.y = pinch.y0 + ((a.y + b.y) / 2 - pinch.m0.y);
      sel.touched = true; pinch.moved = true; sync(); render(); return;
    }
    if (op && op.t !== 'none' && sel) {
      op.moved = true; sel.touched = true;
      if (op.t === 'move') { sel.x = p.x + op.dx; sel.y = p.y + op.dy; }
      else if (op.t === 'scale') sel.scale = clamp(op.s0 * Math.hypot(p.x - sel.x, p.y - sel.y) / op.d0, 0.1, 4);
      else { var r = normRot(Math.atan2(p.y - sel.y, p.x - sel.x) * 180 / Math.PI + 90); [0, 90, -90, 180, -180].forEach(function (q) { if (Math.abs(r - q) < 3.5) r = q; }); sel.rot = r; }
      sync(); render();
    } else if (op && op.t === 'none' && Math.hypot(p.x - op.sx, p.y - op.sy) > 10 * kScale()) op.moved = true;
  });
  function endPtr(e) {
    delete pointers[e.pointerId];
    var moved = (op && op.moved && op.t !== 'none') || (pinch && pinch.moved), tapEmpty = op && op.t === 'none' && !op.moved;
    if (nPtr() < 2) pinch = null;
    if (nPtr() === 0) {
      op = null;
      if (moved) commit(); else if (tapEmpty && sel) { sel = null; }
      render();
    }
  }
  cv.addEventListener('pointerup', endPtr); cv.addEventListener('pointercancel', endPtr);
  var wheelT = 0;
  cv.addEventListener('wheel', function (e) {
    if (!sel || !(e.ctrlKey || e.metaKey)) return; e.preventDefault();
    sel.scale = clamp(sel.scale * Math.exp(-e.deltaY * 0.0015), 0.1, 4); sel.touched = true; sync(); render();
    clearTimeout(wheelT); wheelT = setTimeout(commit, 350);
  }, { passive: false });

  /* ---------- selected-item toolbar + adjust dialog ---------- */
  $('tFit').addEventListener('click', function () { if (!sel) return; sel.touched = false; fit(sel); commit(); render(); });
  $('tFlip').addEventListener('click', function () { if (!sel) return; sel.flip = !sel.flip; sel.touched = true; commit(); render(); });
  $('tDel').addEventListener('click', function () { if (sel) removeLayer(sel); });
  $('tAdj').addEventListener('click', function () {
    if (!sel) return;
    $('adjTitle').textContent = 'Adjust ' + sel.name.toLowerCase();
    $('aScale').value = Math.round(sel.scale * 100); $('aRot').value = Math.round(sel.rot); $('aOp').value = Math.round(sel.op * 100);
    var cut = sel.user && !sel.hasAlpha; $('cutBox').hidden = !cut;
    if (cut) { $('aBg').checked = sel.bg; $('aTol').value = sel.tol; $('aTol').disabled = !sel.bg; }
    outs(); $('dAdj').showModal();
  });
  function outs() { $('oScale').textContent = $('aScale').value + '%'; $('oRot').textContent = $('aRot').value + '°'; $('oOp').textContent = $('aOp').value + '%'; $('oTol').textContent = $('aTol').value; }
  function adj(fn) { return function () { if (!sel) return; sel.touched = true; fn(sel); outs(); render(); }; }
  $('aScale').addEventListener('input', adj(function (L) { L.scale = $('aScale').value / 100; }));
  $('aRot').addEventListener('input', adj(function (L) { L.rot = +$('aRot').value; }));
  $('aOp').addEventListener('input', adj(function (L) { L.op = $('aOp').value / 100; }));
  $('aTol').addEventListener('input', adj(function (L) { L.tol = +$('aTol').value; process(L); }));
  ['aScale', 'aRot', 'aOp', 'aTol'].forEach(function (i) { $(i).addEventListener('change', function () { if (sel) { commit(); saveCutout(sel); } }); });
  $('aBg').addEventListener('change', function () { if (!sel) return; sel.bg = $('aBg').checked; $('aTol').disabled = !sel.bg; process(sel); commit(); render(); saveCutout(sel); });
  $('aDone').addEventListener('click', function () { $('dAdj').close(); });

  /* ---------- the closet (horizontal rows by section) ---------- */
  var rowsEl = $('rows'), chipsEl = $('chips');
  function slotTitle(id) { return SLOTS.filter(function (s) { return s.id === id; })[0].t; }
  function makeCard(item) {
    itemsById[item.id] = item;
    var b = el('button', 'card'); b.type = 'button'; b.setAttribute('role', 'listitem'); b.setAttribute('aria-pressed', 'false'); b.dataset.id = item.id;
    b.setAttribute('aria-label', item.name);
    var th = el('span', 'th'), im = new Image(); im.alt = ''; im.draggable = false;
    im.src = item.thumb; th.appendChild(im);
        var ck = el('span', 'ck'); ck.innerHTML = CHECK; th.appendChild(ck);
    var nm = el('span', 'nm'); nm.textContent = item.name;
    b.appendChild(th); b.appendChild(nm);
    var lp = 0, fired = false;
    b.addEventListener('click', function () { if (fired) { fired = false; return; } wear(item); });
    if (item.user) {
      b.addEventListener('pointerdown', function () { fired = false; clearTimeout(lp); lp = setTimeout(function () { fired = true; haptic(); editItem(item); }, 520); });
      ['pointerup', 'pointerleave', 'pointercancel', 'pointermove'].forEach(function (n) { b.addEventListener(n, function () { clearTimeout(lp); }); });
      b.addEventListener('contextmenu', function (e) { e.preventDefault(); editItem(item); });
    }
    return b;
  }
  function addCard(slot) {
    var b = el('button', 'card add'); b.type = 'button'; b.setAttribute('role', 'listitem'); b.setAttribute('aria-label', 'Add your own ' + slotTitle(slot).toLowerCase());
    b.innerHTML = '<span class="th"><svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></span><span class="nm">Add yours</span>';
    b.addEventListener('click', function () { pickClothes(slot); });
    return b;
  }
  function fillRow(slot) {
    var sc = $('sc-' + slot), sec = $('row-' + slot); sc.textContent = '';
    sc.appendChild(addCard(slot));
    var mine = userItems.filter(function (u) { return u.slot === slot; }).sort(function (a, b) { return b.rec.created - a.rec.created; });
    mine.forEach(function (u) { sc.appendChild(makeCard(u)); });
    sec.querySelector('h3 span').textContent = mine.length + (mine.length === 1 ? ' item' : ' items');
    refreshWorn(); closetState();
  }
  function buildCloset() {
    rowsEl.textContent = ''; chipsEl.textContent = '';
    SLOTS.forEach(function (s) {
      var sec = el('section', 'row'); sec.id = 'row-' + s.id;
      var hd = el('div', 'rowh'), h3 = el('h3'), cnt = el('span'), add = el('button');
      h3.textContent = s.t; h3.appendChild(cnt); add.type = 'button'; add.textContent = '+ Add yours'; add.setAttribute('aria-label', 'Add your own ' + s.t.toLowerCase());
      add.addEventListener('click', function () { pickClothes(s.id); });
      hd.appendChild(h3); hd.appendChild(add);
      var sc = el('div', 'scroller'); sc.id = 'sc-' + s.id; sc.setAttribute('role', 'list'); sc.setAttribute('aria-label', s.t);
      var l = el('button', 'nav l'), r = el('button', 'nav r');
      l.type = r.type = 'button'; l.setAttribute('aria-label', 'Scroll left'); r.setAttribute('aria-label', 'Scroll right');
      l.innerHTML = '<svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg>'; r.innerHTML = '<svg viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg>';
      l.addEventListener('click', function () { sc.scrollBy({ left: -sc.clientWidth * 0.8, behavior: 'smooth' }); });
      r.addEventListener('click', function () { sc.scrollBy({ left: sc.clientWidth * 0.8, behavior: 'smooth' }); });
      sec.appendChild(hd); sec.appendChild(l); sec.appendChild(r); sec.appendChild(sc); rowsEl.appendChild(sec);
      var cb = el('button', 'cb'); cb.type = 'button'; cb.textContent = s.t; cb.dataset.slot = s.id;
      cb.addEventListener('click', function () { rowsEl.scrollTo({ top: sec.offsetTop - 4, behavior: 'smooth' }); if (sheetH() < innerHeight * 0.3) setSheet(Math.round(innerHeight * 0.42)); });
      chipsEl.appendChild(cb);
      fillRow(s.id);
    });
    activeChip(); closetState();
  }
  var wasEmpty = null, storeLoaded = false;
  function closetState() {
    if (!storeLoaded) return;
    var empty = userItems.length === 0;
    $('sheet').classList.toggle('empty', empty); $('app').classList.toggle('noclothes', empty);
    if (empty && wasEmpty !== true) setSheet(Math.round(window.innerHeight * 0.5));
    if (!empty && wasEmpty === true) setSheet(Math.round(window.innerHeight * 0.42));
    wasEmpty = empty;
  }
  function activeChip() {
    var top = rowsEl.scrollTop + 30, cur = SLOTS[0].id;
    SLOTS.forEach(function (s) { if ($('row-' + s.id).offsetTop <= top) cur = s.id; });
    [].forEach.call(chipsEl.children, function (c) {
      var on = c.dataset.slot === cur; c.classList.toggle('on', on);
      if (on && c._was !== true) { try { c.scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' }); } catch (e) { /* ignore */ } }
      c._was = on;
    });
  }
  var rowsRaf = 0; rowsEl.addEventListener('scroll', function () { cancelAnimationFrame(rowsRaf); rowsRaf = requestAnimationFrame(activeChip); }, { passive: true });
  function refreshWorn() {
    var worn = {}; layers.forEach(function (l) { worn[l.itemId] = 1; });
    [].forEach.call(document.querySelectorAll('.card[data-id]'), function (c) { c.setAttribute('aria-pressed', worn[c.dataset.id] ? 'true' : 'false'); });
  }

  /* ---------- the closet sheet (drag to resize) ---------- */
  var sheet = $('sheet'), grab = $('grab'), gdrag = null;
  function sheetH() { return sheet.offsetHeight; }
  function setSheet(h) { sheet.style.setProperty('--sh', Math.round(h) + 'px'); }
  function snaps() { var H = window.innerHeight; return [150, Math.round(H * 0.42), Math.round(H * 0.78)]; }
  function snapTo(h) { var s = snaps(); setSheet(s.reduce(function (a, b) { return Math.abs(b - h) < Math.abs(a - h) ? b : a; })); }
  grab.addEventListener('pointerdown', function (e) { gdrag = { y: e.clientY, h: sheetH(), moved: false }; try { grab.setPointerCapture(e.pointerId); } catch (x) { /* ignore */ } });
  grab.addEventListener('pointermove', function (e) { if (!gdrag) return; var s = snaps(), dy = gdrag.y - e.clientY; if (Math.abs(dy) > 3) gdrag.moved = true; setSheet(clamp(gdrag.h + dy, s[0], s[2])); });
  function gEnd() { if (!gdrag) return; var s = snaps(); if (!gdrag.moved) snapTo(sheetH() > s[1] + 20 ? s[1] : s[2]); else snapTo(sheetH()); gdrag = null; }
  grab.addEventListener('pointerup', gEnd); grab.addEventListener('pointercancel', gEnd);
  grab.addEventListener('keydown', function (e) { var s = snaps(), h = sheetH(); if (e.key === 'ArrowUp') { e.preventDefault(); setSheet(h < s[1] - 5 ? s[1] : s[2]); } else if (e.key === 'ArrowDown') { e.preventDefault(); setSheet(h > s[1] + 5 ? s[1] : s[0]); } });
  setSheet(Math.round(window.innerHeight * 0.42));

  /* ---------- your own clothes (saved only on this device) ---------- */
  function pickClothes(slot) { pickSlot = slot; $('fClo').click(); }
  var pickSlot = 'top';
  $('fClo').addEventListener('change', function (e) { var fs = [].slice.call(e.target.files), slot = pickSlot; e.target.value = ''; fs.forEach(function (f) { addUserItem(slot, f); }); });
  function makeThumb(img) {
    var c = el('canvas'), s = Math.min(1, 150 / Math.max(img.width, img.height));
    c.width = Math.max(1, Math.round(img.width * s)); c.height = Math.max(1, Math.round(img.height * s));
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); return c.toDataURL('image/png');
  }
  function addUserItem(slot, file) {
    if (!/^image\//.test(file.type || 'image/')) { toast('Skipped a file that is not an image.'); return; }
    var url = URL.createObjectURL(file), im = new Image();
    im.onload = function () {
      var s = Math.min(1, GMAX / Math.max(im.naturalWidth, im.naturalHeight)), c = el('canvas');
      c.width = Math.max(1, Math.round(im.naturalWidth * s)); c.height = Math.max(1, Math.round(im.naturalHeight * s));
      c.getContext('2d').drawImage(im, 0, 0, c.width, c.height); URL.revokeObjectURL(url);
      var tmp = { src: c, hasAlpha: hasAlphaPx(c), bg: true, tol: 40, img: null }; process(tmp);
      c.toBlob(function (blob) {
        var rec = { id: 'u' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), slot: slot, name: (file.name || 'My item').replace(/\.[^.]+$/, '').slice(0, 28) || 'My item', src: blob, thumb: makeThumb(tmp.img), hasAlpha: tmp.hasAlpha, bg: true, tol: 40, created: Date.now() };
        var item = { id: rec.id, slot: slot, name: rec.name, user: true, thumb: rec.thumb, rec: rec, hasAlpha: rec.hasAlpha, bg: true, tol: 40, canvas: c };
        userItems.push(item); M.store.put(rec).catch(function () { /* ignore */ }); fillRow(slot); refreshMenu();
        try { if (navigator.storage && navigator.storage.persist) navigator.storage.persist(); } catch (e) { /* ignore */ }
        $('sc-' + slot).scrollTo({ left: 0, behavior: 'smooth' });
        if (hasImg) wear(item); else toast('Saved to your clothes. Add your photo to try it on.');
      }, 'image/png');
    };
    im.onerror = function () { toast('Could not read that clothing photo.'); };
    im.src = url;
  }
  var saveT = 0;
  function saveCutout(L) {
    if (!L.user) return; clearTimeout(saveT);
    saveT = setTimeout(function () {
      var item = itemsById[L.itemId]; if (!item) return;
      item.bg = L.bg; item.tol = L.tol; item.rec.bg = L.bg; item.rec.tol = L.tol; item.thumb = item.rec.thumb = makeThumb(L.img);
      M.store.put(item.rec).catch(function () { /* ignore */ });
      var card = document.querySelector('.card[data-id="' + item.id + '"] img'); if (card) card.src = item.thumb;
    }, 450);
  }
  var editing = null;
  function editItem(item) {
    editing = item; $('iName').value = item.name;
    var s = $('iSlot'); s.textContent = '';
    SLOTS.forEach(function (x) { var o = el('option'); o.value = x.id; o.textContent = x.t; if (x.id === item.slot) o.selected = true; s.appendChild(o); });
    $('dItem').showModal();
  }
  $('iCancel').addEventListener('click', function () { $('dItem').close(); });
  $('iSave').addEventListener('click', function () {
    if (!editing) return; var old = editing.slot;
    editing.name = ($('iName').value || '').trim().slice(0, 40) || 'My item'; editing.slot = $('iSlot').value; editing.rec.name = editing.name; editing.rec.slot = editing.slot;
    layers.forEach(function (l) { if (l.itemId === editing.id) { l.name = editing.name; } });
    M.store.put(editing.rec).catch(function () { /* ignore */ }); fillRow(old); if (editing.slot !== old) fillRow(editing.slot);
    $('dItem').close(); editing = null;
  });
  $('iDel').addEventListener('click', function () {
    if (!editing) return; var it = editing, slot = it.slot;
    layers = layers.filter(function (l) { return l.itemId !== it.id; }); if (sel && sel.itemId === it.id) sel = null;
    userItems = userItems.filter(function (u) { return u !== it; }); delete itemsById[it.id];
    M.store.del(it.id).catch(function () { /* ignore */ }); fillRow(slot); commit(); render(); refreshMenu(); $('dItem').close(); editing = null;
  });

  /* ---------- save / share ---------- */
  function exportBlob() {
    return new Promise(function (res) {
      var c = el('canvas'); c.width = base.width; c.height = base.height; var x = c.getContext('2d'); x.drawImage(base, 0, 0);
      if (mode === 'generate' && genImg) x.drawImage(genImg, 0, 0); else layers.forEach(function (L) { if (!L.hidden) drawLayer(x, L); }); c.toBlob(res, 'image/jpeg', 0.92);
    });
  }
  $('save').addEventListener('click', function () {
    if (!hasImg) return;
    exportBlob().then(function (blob) {
      var file = null; try { file = new File([blob], 'photoperfect-look.jpg', { type: 'image/jpeg' }); } catch (e) { /* ignore */ }
      if (file && navigator.canShare && navigator.canShare({ files: [file] })) {
        return navigator.share({ files: [file], title: 'My PhotoPerfect look' }).catch(function (e) { if (!e || e.name !== 'AbortError') return download(blob); });
      }
      return download(blob);
    });
  });
  function download(blob) {
    return Promise.resolve().then(function () { return window.claude && window.claude.use ? window.claude.use('downloads') : null; })
      .then(function (d) {
        if (d) return d.save({ filename: 'photoperfect-look.jpg', data: blob });
        var a = el('a'); a.href = URL.createObjectURL(blob); a.download = 'photoperfect-look.jpg'; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000); toast('Saved to your downloads.');
      }).catch(function (e) { if (!e || e.code !== 'declined') toast('Could not save here. Press and hold the photo to save it.'); });
  }
  var cmp = $('cmp');
  cmp.addEventListener('pointerdown', function () { if (!hasImg) return; showOrig = true; cmp.classList.add('on'); render(); });
  ['pointerup', 'pointerleave', 'pointercancel'].forEach(function (n) { cmp.addEventListener(n, function () { if (showOrig) { showOrig = false; cmp.classList.remove('on'); render(); } }); });
  cmp.addEventListener('contextmenu', function (e) { e.preventDefault(); });

  /* ---------- inputs for the photo ---------- */
  function onPhoto(e) { var f = e.target.files[0]; e.target.value = ''; if (f) loadPhoto(f); }
  $('fCam').addEventListener('change', onPhoto); $('fLib').addEventListener('change', onPhoto);
  $('bCam').addEventListener('click', function () { $('fCam').click(); });
  $('bLib').addEventListener('click', function () { $('fLib').click(); });
  $('bMan').addEventListener('click', useMannequin);
  $('swap').addEventListener('click', function () { $('fLib').click(); });
  $('stage').addEventListener('dragover', function (e) { e.preventDefault(); });
  $('stage').addEventListener('drop', function (e) {
    e.preventDefault(); var f = e.dataTransfer && e.dataTransfer.files[0]; if (!f) return;
    if (!hasImg) loadPhoto(f); else addUserItem('top', f);
  });

  /* ---------- menu, install, offline ---------- */
  var deferred = null, isIOS = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  var standalone = (window.matchMedia && matchMedia('(display-mode: standalone)').matches) || navigator.standalone === true;
  window.addEventListener('beforeinstallprompt', function (e) { e.preventDefault(); deferred = e; $('bInstall').hidden = false; });
  window.addEventListener('appinstalled', function () { deferred = null; $('bInstall').hidden = true; toast('PhotoPerfect is installed.'); });
  $('bInstall').addEventListener('click', function () { if (!deferred) return; deferred.prompt(); deferred.userChoice.then(function () { deferred = null; $('bInstall').hidden = true; }); });
  if (isIOS && !standalone) {
    var dismissed = false; try { dismissed = localStorage.getItem('mirrored-ios') === '1'; } catch (e) { /* ignore */ }
    if (!dismissed) $('ios').hidden = false;
    $('iosNote').hidden = false;
  }
  $('iosX').addEventListener('click', function () { $('ios').hidden = true; try { localStorage.setItem('mirrored-ios', '1'); } catch (e) { /* ignore */ } });
  function offlineReady() {
    if (!('caches' in window)) return Promise.resolve(null);
    return caches.keys().then(function (ks) {
      var k = ks.filter(function (x) { return /^mirrored-.*-ai$/.test(x); })[0]; if (!k) return false;
      return caches.open(k).then(function (c) { return c.keys(); }).then(function (r) { return r.length >= 8; });
    }).catch(function () { return false; });
  }
  function refreshMenu() {
    var s = M.pose.state();
    $('mAi').textContent = s === 'ready' ? 'Ready' : s === 'failed' ? 'Unavailable' : s === 'loading' ? 'Loading…' : 'Starts when needed';
    var gs = LIGHT ? M.gen.status() : M.fashn.state(); $('mGen').textContent = gs === 'ready' ? 'Ready' : gs === 'missing' ? 'Not installed' : gs === 'failed' ? 'Unavailable' : gs === 'unknown' ? 'Not checked' : 'Preparing…';
    $('mCloset').textContent = userItems.length + (userItems.length === 1 ? ' item' : ' items') + (M.store.persistent() ? '' : ' (not saved)');
    offlineReady().then(function (ok) { $('mOff').textContent = ok === null ? 'Not in this browser' : ok ? 'Yes' : ('serviceWorker' in navigator && /^https?:/.test(location.protocol)) ? 'Getting ready…' : 'After install from the web'; });
  }
  $('menu').addEventListener('click', function () { refreshMenu(); $('dMenu').showModal(); });
  $('mClose').addEventListener('click', function () { $('dMenu').close(); });
  var clearArm = 0;
  $('bClear').addEventListener('click', function () {
    var b = $('bClear');
    if (!clearArm) { b.textContent = 'Tap again to delete all my clothes'; clearArm = setTimeout(function () { clearArm = 0; b.textContent = 'Clear my clothes'; }, 3500); return; }
    clearTimeout(clearArm); clearArm = 0; b.textContent = 'Clear my clothes';
    var ids = {}; userItems.forEach(function (u) { ids[u.id] = 1; });
    layers = layers.filter(function (l) { return !ids[l.itemId]; }); sel = null; userItems = [];
    M.store.clear().catch(function () { /* ignore */ }); buildCloset(); commit(); render(); refreshMenu(); toast('Your clothes were deleted from this device.');
  });
  [].forEach.call(document.querySelectorAll('dialog'), function (d) { d.addEventListener('click', function (e) { if (e.target === d) d.close(); }); });

  /* ---------- keyboard (desktop) ---------- */
  document.addEventListener('keydown', function (e) {
    if (!hasImg || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName || '') || document.querySelector('dialog[open]')) return;
    var k = e.key, step = Math.max(1, cv.width / 400) * (e.shiftKey ? 8 : 1), mod = e.ctrlKey || e.metaKey;
    if (mod && k.toLowerCase() === 'z') { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if (mod && k.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
    if ((k === 'c' || k === 'C') && !mod) { if (!showOrig) { showOrig = true; render(); } return; }
    if (!sel) return;
    var ch = true;
    if (k === 'ArrowLeft') sel.x -= step; else if (k === 'ArrowRight') sel.x += step; else if (k === 'ArrowUp') sel.y -= step; else if (k === 'ArrowDown') sel.y += step;
    else if (k === '+' || k === '=') sel.scale = clamp(sel.scale * (e.shiftKey ? 1.1 : 1.03), 0.1, 4); else if (k === '-' || k === '_') sel.scale = clamp(sel.scale / (e.shiftKey ? 1.1 : 1.03), 0.1, 4);
    else if (k === '[') sel.rot = normRot(sel.rot - (e.shiftKey ? 10 : 2)); else if (k === ']') sel.rot = normRot(sel.rot + (e.shiftKey ? 10 : 2));
    else if (k === 'Delete' || k === 'Backspace') { e.preventDefault(); removeLayer(sel); return; }
    else if (k === 'Escape') { sel = null; render(); return; } else ch = false;
    if (ch) { e.preventDefault(); sel.touched = true; render(); clearTimeout(wheelT); wheelT = setTimeout(commit, 400); }
  });
  document.addEventListener('keyup', function (e) { if ((e.key === 'c' || e.key === 'C') && showOrig) { showOrig = false; render(); } });


  /* ---------- empty closet onboarding ---------- */
  (function () {
    var g = $('onbGrid');
    SLOTS.forEach(function (sl) {
      var b = el('button', 'btn'); b.type = 'button'; b.textContent = sl.t; b.addEventListener('click', function () { pickClothes(sl.id); }); g.appendChild(b);
    });
  })();

  /* ---------- modes: Overlay (instant) and Generate (local AI image) ---------- */
  function setMode(m) {
    mode = m; $('app').classList.toggle('gen', m === 'generate');
    [].forEach.call(document.querySelectorAll('#modes button'), function (b) { var on = b.dataset.mode === m; b.classList.toggle('on', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); });
    if (m === 'generate') { sel = null; (LIGHT ? M.gen : M.fashn).probe().then(refreshMenu); }
    render();
  }
  [].forEach.call(document.querySelectorAll('#modes button'), function (b) { b.addEventListener('click', function () { setMode(b.dataset.mode); }); });
  function genUI() {
    var on = mode === 'generate' && hasImg && !genBusy;
    $('genbar').hidden = !on;
    $('genGo').disabled = !layers.length;
    $('genGo').querySelector('span').textContent = genImg ? 'Regenerate' : 'Generate look';
    $('genEdit').hidden = !genImg;
    $('genMix').hidden = !(genImg && genImg.remix);
    $('genHint').hidden = !(on && !layers.length && !genImg);
  }
  function genProgress(text, frac) {
    var p = $('genprog'); p.hidden = text == null; if (text == null) return;
    $('gpText').textContent = text; var bar = $('gpBar'); bar.style.width = (frac == null ? 100 : Math.round(frac * 100)) + '%'; bar.classList.toggle('ind', frac == null);
  }
  function layerDescs() {
    return layers.filter(function (L) { return !L.hidden; }).map(function (L) { var s = lsize(L); return { img: L.img, x: L.x, y: L.y, w: s.w, h: s.h, rot: L.rot, flip: L.flip, slot: L.slot, name: L.name }; });
  }
  if (AI && LIGHT) $('genStr').hidden = false;
  try { var ps = localStorage.getItem('pp_steps'); if (ps) $('genSpeed').value = ps; } catch (e) { /* ignore */ }
  $('genRange').addEventListener('input', function () { if (genImg && genImg.remix) { genImg.remix(this.value / 100); render(); } });
  $('genEdit').addEventListener('click', function () { genImg = null; render(); });
  $('genGo').addEventListener('click', function () {
    if (genBusy || !hasImg || !layers.length) return;
    genBusy = true; genUI(); genProgress('Checking for the on-device model…', null);
    var mytoken = token;
    var steps = +$('genSpeed').value || 20;
    try { localStorage.setItem('pp_steps', String(steps)); } catch (e) { /* ignore */ }
    (LIGHT ? M.gen.run({ ai: AI, t: 100 + (+$('genStrR').value) / 100 * 600, base: base, layers: layerDescs(), onProgress: genProgress })
      : M.fashn.run({ steps: steps, base: base, layers: layerDescs(), onProgress: genProgress })).then(function (out) {
      if (mytoken !== token) return;
      genImg = out; haptic();
    }).catch(function (e) {
      if (e && e.code === 'no-model') { $('dGen').showModal(); }
      else { toast((e && e.userMessage) || 'Generate did not work on this device. Overlay still works.'); if (window.console) console.warn('generate failed', e); }
    }).then(function () { genBusy = false; genProgress(null); render(); refreshMenu(); });
  });
  $('gClose').addEventListener('click', function () { $('dGen').close(); });

  /* ---------- start-up ---------- */
  buildCloset();
  M.store.init().then(function () { return M.store.all(); }).then(function (recs) {
    storeLoaded = true;
    userItems = recs.map(function (r) { return { id: r.id, slot: r.slot, name: r.name, user: true, thumb: r.thumb, rec: r, hasAlpha: r.hasAlpha, bg: r.bg, tol: r.tol }; });
    if (userItems.length) { SLOTS.forEach(function (s) { fillRow(s.id); }); }
    closetState();
    refreshMenu();
  }).catch(function () { storeLoaded = true; closetState(); /* closet still works in memory */ });
  var warm = function () { M.pose.load().catch(function () { /* shown in the status chip */ }); };
  if (window.requestIdleCallback) requestIdleCallback(warm, { timeout: 2500 }); else setTimeout(warm, 600);

  if ('serviceWorker' in navigator && /^https?:$/.test(location.protocol)) {
    navigator.serviceWorker.register('sw.js').catch(function () { /* offline install unavailable in this context */ });
    var tries = 0, poll = setInterval(function () { offlineReady().then(function (ok) { if (ok || ++tries > 30) { clearInterval(poll); refreshMenu(); } }); }, 2000);
  }
  window.MirroredDebug = { state: function () { return { hasImg: hasImg, body: body, layers: layers.map(function (l) { return { slot: l.slot, x: l.x, y: l.y, w0: l.w0, hk: l.hk, rot: l.rot }; }) }; } };
})();
