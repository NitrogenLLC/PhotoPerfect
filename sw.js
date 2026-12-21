/* PhotoPerfect service worker.
 * Precaches the app shell and the on-device AI files so the app works fully offline.
 * To ship an update: change VERSION below (any edit to the files list or code needs a new VERSION). */
const VERSION = 'mirrored-v6';
const SHELL_CACHE = VERSION + '-shell';
const AI_CACHE = VERSION + '-ai';
const RUN_CACHE = VERSION + '-run';

const SHELL = [
  './', 'index.html', 'manifest.webmanifest',
  'css/app.css',
  'js/store.js', 'js/pose.js', 'js/gen.js', 'js/app.js',
  'icons/icon.svg', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/icon-maskable-512.png', 'icons/apple-touch-icon.png'
];

// MediaPipe Pose (SIMD build). The non-SIMD build is cached on first use for very old devices.
const AI = [
  'vendor/mediapipe/pose/pose.js',
  'vendor/mediapipe/pose/pose_solution_packed_assets_loader.js',
  'vendor/mediapipe/pose/pose_solution_packed_assets.data',
  'vendor/mediapipe/pose/pose_solution_simd_wasm_bin.js',
  'vendor/mediapipe/pose/pose_solution_simd_wasm_bin.wasm',
  'vendor/mediapipe/pose/pose_solution_simd_wasm_bin.data',
  'vendor/mediapipe/pose/pose_landmark_full.tflite',
  'vendor/mediapipe/pose/pose_web.binarypb'
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const shell = await caches.open(SHELL_CACHE);
    await shell.addAll(SHELL);
    const ai = await caches.open(AI_CACHE);
    // Best effort: if one file fails (flaky network), the fetch handler caches it on first use.
    await Promise.allSettled(AI.map(async (url) => {
      const res = await fetch(url);
      if (res.ok) await ai.put(url, res);
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keep = new Set([SHELL_CACHE, AI_CACHE, RUN_CACHE]);
    for (const key of await caches.keys()) {
      if (key.startsWith('mirrored-') && !keep.has(key)) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;   // never touch third-party requests
  if (url.pathname.indexOf('/models/') >= 0) return;  // big generate models are cached by the app itself

  event.respondWith((async () => {
    const hit = await caches.match(req, { ignoreSearch: true });
    if (hit) return hit;
    try {
      const res = await fetch(req);
      if (res.ok && res.status === 200) {
        const isAI = url.pathname.includes('/vendor/');
        const cache = await caches.open(isAI ? AI_CACHE : RUN_CACHE);
        cache.put(req, res.clone());
      }
      return res;
    } catch (err) {
      if (req.mode === 'navigate') {
        const shell = await caches.match('index.html');
        if (shell) return shell;
      }
      throw err;
    }
  })());
});
