/* On-device body understanding (MediaPipe Pose, bundled in vendor/, no network needed).
 * Turns 33 body landmarks into a small "body" object the fitter uses to place clothes. */
(function () {
  'use strict';
  var M = window.M = window.M || {};
  var pose = null, loading = null, pending = null, state = 'idle';
  var listeners = [];

  function setState(s) { state = s; listeners.forEach(function (f) { f(s); }); }
  function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }
  function mid(a, b) { return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }
  function ang(a, b) { return Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI; }

  function load() {
    if (loading) return loading;
    setState('loading');
    loading = new Promise(function (res, rej) {
      try {
        if (typeof Pose === 'undefined') throw new Error('pose runtime missing');
        pose = new Pose({ locateFile: function (f) { return 'vendor/mediapipe/pose/' + f; } });
        pose.setOptions({ modelComplexity: 1, smoothLandmarks: false, enableSegmentation: false, minDetectionConfidence: 0.4 });
        pose.onResults(function (r) { if (pending) { var p = pending; pending = null; p(r); } });
        pose.initialize().then(function () { setState('ready'); res(); }, function (e) { setState('failed'); rej(e); });
      } catch (e) { setState('failed'); rej(e); }
    });
    loading.catch(function () { loading = null; });
    return loading;
  }

  function detect(canvas) {
    return load().then(function () {
      return new Promise(function (res, rej) {
        pending = res;
        pose.send({ image: canvas }).catch(function (e) { pending = null; rej(e); });
      });
    }).then(function (r) { return (r && r.poseLandmarks) || null; });
  }

  /* m: measured parts {sh:[l,r] required, hp, an, ey, er, footY}. Anything missing is estimated from proportions. */
  function build(m, approx) {
    var sh = m.sh, B = { approx: !!approx };
    B.shMid = mid(sh[0], sh[1]); B.shDist = dist(sh[0], sh[1]); B.shAng = ang(sh[0], sh[1]);
    var a = B.shAng * Math.PI / 180, u = { x: -Math.sin(a), y: Math.cos(a) };
    if (m.hp) {
      B.hasHips = true; B.hipMid = mid(m.hp[0], m.hp[1]); B.hipDist = dist(m.hp[0], m.hp[1]); B.hipAng = ang(m.hp[0], m.hp[1]);
      B.torso = dist(B.shMid, B.hipMid);
    } else {
      B.torso = B.shDist * 1.3; B.hipMid = { x: B.shMid.x + u.x * B.torso, y: B.shMid.y + u.y * B.torso };
      B.hipDist = B.shDist * 0.74; B.hipAng = B.shAng;
    }
    if (m.an) {
      B.hasAnk = true; B.ankMid = mid(m.an[0], m.an[1]); B.ankDist = dist(m.an[0], m.an[1]); B.leg = dist(B.hipMid, B.ankMid);
    } else {
      B.leg = B.torso * 1.7; B.ankMid = { x: B.hipMid.x + u.x * B.leg, y: B.hipMid.y + u.y * B.leg }; B.ankDist = B.hipDist * 1.15;
    }
    B.footY = m.footY != null ? m.footY : B.ankMid.y + B.leg * 0.07;
    if (m.ey) {
      B.eyeMid = mid(m.ey[0], m.ey[1]); B.eyeDist = dist(m.ey[0], m.ey[1]); B.eyeAng = ang(m.ey[0], m.ey[1]);
    } else {
      B.eyeDist = B.shDist * 0.2; B.eyeMid = { x: B.shMid.x - u.x * B.shDist * 0.68, y: B.shMid.y - u.y * B.shDist * 0.68 }; B.eyeAng = B.shAng;
    }
    B.headW = Math.max(m.er ? dist(m.er[0], m.er[1]) : 0, B.eyeDist * 2.4);
    return B;
  }

  function fromLandmarks(lm, W, H) {
    function P(i) { var q = lm[i]; return { x: q.x * W, y: q.y * H, v: q.visibility == null ? 1 : q.visibility }; }
    function pr(a, b) { var p = P(a), q = P(b); return p.x <= q.x ? [p, q] : [q, p]; }
    var sh = pr(11, 12);
    if (sh[0].v < 0.4 || sh[1].v < 0.4 || dist(sh[0], sh[1]) < 8) return null;
    var m = { sh: sh }, hp = pr(23, 24), an = pr(27, 28), ey = pr(2, 5), er = pr(7, 8), he = pr(29, 30), ft = pr(31, 32);
    var shMidY = (sh[0].y + sh[1].y) / 2, shD = dist(sh[0], sh[1]);
    if (hp[0].v > 0.5 && hp[1].v > 0.5 && (hp[0].y + hp[1].y) / 2 > shMidY + shD * 0.5) m.hp = hp;
    if (m.hp && an[0].v > 0.5 && an[1].v > 0.5 && (an[0].y + an[1].y) / 2 < H * 1.02) {
      m.an = an;
      var ys = [he[0], he[1], ft[0], ft[1]].filter(function (p) { return p.v > 0.4; }).map(function (p) { return p.y; });
      if (ys.length) m.footY = Math.max.apply(null, ys);
    }
    if (ey[0].v > 0.5 && ey[1].v > 0.5) m.ey = ey;
    if (er[0].v > 0.5 && er[1].v > 0.5) m.er = er;
    return build(m, false);
  }

  /* No body found: guess a centred person so items still land somewhere sensible. */
  function approx(W, H) {
    var full = H / W > 1.45, d = full ? W * 0.36 : W * 0.46, y = full ? H * 0.22 : H * 0.38;
    return build({ sh: [{ x: W / 2 - d / 2, y: y }, { x: W / 2 + d / 2, y: y }] }, true);
  }

  /* The built-in mannequin is drawn by app.js on an 800x1700 canvas; these are its joints. */
  function mannequin() {
    return build({
      sh: [{ x: 235, y: 370 }, { x: 565, y: 370 }], hp: [{ x: 281, y: 838 }, { x: 519, y: 838 }],
      an: [{ x: 330, y: 1584 }, { x: 470, y: 1584 }], footY: 1640,
      ey: [{ x: 365, y: 150 }, { x: 435, y: 150 }], er: [{ x: 318, y: 160 }, { x: 482, y: 160 }]
    }, false);
  }

  M.pose = {
    load: load, detect: detect, fromLandmarks: fromLandmarks, approx: approx, mannequin: mannequin,
    state: function () { return state; }, onState: function (f) { listeners.push(f); }
  };
})();
