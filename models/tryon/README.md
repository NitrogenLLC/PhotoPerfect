# Generate-mode model (not bundled, you build it once)

Generate runs a small one-step diffusion model fully on the device (ONNX Runtime Web, WebGPU). PhotoPerfect lays your garment on your photo (Overlay), then the model re-renders that area so shading, seams and fabric look photographic. Nothing is uploaded.

## Build it without installing Python (GitHub)
Push this project to GitHub, open the repo's **Actions** tab, choose **Build Generate model**, click **Run workflow**. When it finishes, download the **photoperfect-model** file from the bottom of the run page and unzip its contents into `models/tryon/`.

## Or build it on your own computer (from the project root folder)
```
pip install torch diffusers transformers onnx onnxconverter-common safetensors pillow numpy
python tools/sdxs_tools.py check  --image my_overlay.jpg     # optional: see what it does to a photo saved from Overlay mode
python tools/sdxs_tools.py export --out models/tryon          # downloads SDXS from Hugging Face and writes the files below
```
`export` creates, in `models/tryon/`: `unet.onnx` (fp16), `vae_encoder.onnx`, `vae_decoder.onnx`, `prompt_embeds.bin`, `manifest.json`. Host the whole project folder on HTTPS. The model downloads on a user's first Generate tap, is stored on the device, and then works offline.

## Tuning
`--timesteps 500` is how much the model may change your photo (lower keeps more of it, higher changes more; try 300 to 700 with `check`). Several values, e.g. `400,200`, run more steps. `--prompt "..."` changes the text guidance. Re-run `export` after changing them, and bump the version in `manifest.json` so devices re-download.

## Needs
- A phone or laptop browser with WebGPU for the fp16 model. Use `--fp32` to also work without WebGPU (much slower, double the size).
- Check the license of the model you export (SDXS lists OpenRAIL++, and its teacher models have their own terms) before shipping.

## Other models
`tools/sdxs_tools.py` works with other Stable Diffusion style one-step or few-step models via `--repo owner/name` (it expects a diffusers folder). A full try-on model with the manifest `"type"` omitted uses the older three-input format described in `manifest.example.json`.

---

## Realistic try-on (FASHN VTON v1.5)

Generate mode uses FASHN VTON v1.5 (Apache-2.0) with DWPose (Apache-2.0). Build the files with the **Build FASHN VTON model** workflow
(Actions tab), then put everything from the `photoperfect-fashn` artifact in a `fashn/` folder, either next to the app
(`models/fashn/`) or on Hugging Face (the app looks at `https://huggingface.co/NitrogenLLC/photoperfect-sdxs-onnx/resolve/main/fashn/`).
Needs a laptop/PC with a graphics chip and a recent Chrome or Edge (WebGPU). About 2 GB, downloaded once and kept on the device.
To test another location: `?fashn=https://example.com/folder/`.
