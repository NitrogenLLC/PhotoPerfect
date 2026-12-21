# PhotoPerfect — a Nitrogen product

Phone-first virtual try-on PWA. All AI runs on the device (MediaPipe Pose, vendored in `vendor/`). No uploads, no CDN, no cloud calls at runtime.

## Deploy
Host this folder as-is on any static HTTPS host (GitHub Pages, Netlify, Cloudflare Pages). Service workers and install need HTTPS (localhost also works).
Local test: `python3 -m http.server 8000` then open http://localhost:8000

## Modes
- **Overlay**: instant 2D fit of your own clothes onto your photo (pose AI, on device).
- **Generate**: an on-device AI finish. The garment is placed in Overlay, then a small one-step diffusion model (ONNX Runtime Web, WebGPU) re-renders that area. The model is not bundled: build it once with `tools/sdxs_tools.py` (steps in `models/tryon/README.md`).
- There is no built-in wardrobe. Users add photos of their own clothes (saved on the device).

## Install
- Android/Chrome: use the in-app Install button (menu) or the browser prompt.
- iOS/Safari: Share > Add to Home Screen.

## Updating
Change any file, then bump `VERSION` in `sw.js` so installed copies refresh.

## Notes
- Offline after first load (shell + pose model are precached, ~22 MB). The Generate engine (`vendor/ort`, ~45 MB, MIT) and the model are fetched the first time Generate is used, then cached.
- `vendor/mediapipe/` is Apache-2.0 (see LICENSE.txt there).
- Garment cutout is a classical background-removal (plain backgrounds work best). Avoid AGPL cutout models (e.g. @imgly) unless you accept the license.
- Fit is a 2D overlay driven by body landmarks, not cloth simulation.
- Review the legal documents linked in the menu with a lawyer (privacy policy lacks photo/biometric language; AB043 text names "GameCo.").
