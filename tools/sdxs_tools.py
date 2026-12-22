#!/usr/bin/env python3
"""PhotoPerfect: build the on-device "Generate" model.

Two commands (run on a computer, not a phone):

  python tools/sdxs_tools.py check  --image my_overlay.jpg            # quick look at what the AI finish does (no export)
  python tools/sdxs_tools.py export --out models/tryon                # writes the ONNX files + manifest.json for the app

Install first:  pip install torch diffusers transformers onnx onnxconverter-common safetensors pillow numpy

How it works: the app places your garment on your photo (Overlay), then a small one-step diffusion model
(SDXS by default) re-renders that area so shading, seams and fabric look photographic. The garment itself
comes from the overlay. Everything runs on the device.
"""
import argparse, json, os, sys
import numpy as np
import torch

DEFAULT_REPO = "IDKiro/sdxs-512-dreamshaper"
DEFAULT_PROMPT = "a photo of a person wearing clothes, natural lighting, realistic fabric, sharp focus, photograph"
SIZE = 512


# ---------------------------------------------------------------- loading
def load_pipe(repo):
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(repo, torch_dtype=torch.float32, safety_checker=None)
    return pipe.unet.eval(), pipe.vae.eval(), pipe.text_encoder.eval(), pipe.tokenizer, pipe.scheduler


def selftest_parts():
    """Tiny random models so the exporter can be tested without downloads. Output is noise; only the plumbing is real."""
    from diffusers import UNet2DConditionModel, AutoencoderTiny, DDPMScheduler
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32, attention_head_dim=8).eval()
    vae = AutoencoderTiny(encoder_block_out_channels=(16, 16, 16, 16), decoder_block_out_channels=(16, 16, 16, 16),
                          latent_channels=4).eval()
    sch = DDPMScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012, num_train_timesteps=1000)
    ehs = torch.randn(1, 77, 32)
    return unet, vae, ehs, sch


def prompt_embeds(text_encoder, tokenizer, prompt):
    ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        return text_encoder(ids)[0]


# ---------------------------------------------------------------- wrappers with a fixed contract
class Enc(torch.nn.Module):          # image [-1,1] (1,3,H,W) -> latents (1,4,H/8,W/8), already scaled
    def __init__(self, vae):
        super().__init__(); self.vae = vae; self.s = float(getattr(vae.config, "scaling_factor", 1.0))
    def forward(self, x):
        o = self.vae.encode(x)
        z = o.latents if hasattr(o, "latents") else o.latent_dist.mean
        return z * self.s

class Dec(torch.nn.Module):          # latents -> image [-1,1]
    def __init__(self, vae):
        super().__init__(); self.vae = vae; self.s = float(getattr(vae.config, "scaling_factor", 1.0))
    def forward(self, z):
        return self.vae.decode(z / self.s).sample.clamp(-1, 1)

class Unet(torch.nn.Module):         # sample, timestep(1,), encoder_hidden_states -> model output
    def __init__(self, unet):
        super().__init__(); self.unet = unet
    def forward(self, sample, timestep, encoder_hidden_states):
        return self.unet(sample, timestep[0], encoder_hidden_states).sample


# ---------------------------------------------------------------- the refine step (same math as the app)
def alphas(sch):
    ab = getattr(sch, "alphas_cumprod", None)
    if ab is None:
        raise SystemExit("scheduler has no alphas_cumprod")
    return ab.float()

def refine(enc, unet, dec, ehs, ab, pred_type, img, timesteps, seed=7):
    """img: (1,3,H,W) in [-1,1]. Returns refined image (1,3,H,W)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        x0 = enc(img)
        noise = torch.randn(x0.shape, generator=g)
        a = ab[timesteps[0]]
        x = a.sqrt() * x0 + (1 - a).sqrt() * noise
        for i, t in enumerate(timesteps):
            a = ab[t]
            out = unet(x, torch.tensor([float(t)]), ehs)
            if pred_type == "v_prediction":
                x0 = a.sqrt() * x - (1 - a).sqrt() * out
            else:
                x0 = (x - (1 - a).sqrt() * out) / a.sqrt()
            if i + 1 < len(timesteps):
                an = ab[timesteps[i + 1]]
                x = an.sqrt() * x0 + (1 - an).sqrt() * torch.randn(x0.shape, generator=g)
        return dec(x0)


def load_image(path, size):
    from PIL import Image
    im = Image.open(path).convert("RGB"); w, h = im.size
    s = min(size / w, size / h); nw, nh = round(w * s), round(h * s)
    can = Image.new("RGB", (size, size), (128, 128, 128)); box = ((size - nw) // 2, (size - nh) // 2)
    can.paste(im.resize((nw, nh), Image.LANCZOS), box)
    a = torch.from_numpy(np.asarray(can).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    return a, box, (nw, nh), im.size

def to_pil(t):
    from PIL import Image
    a = ((t[0].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a)


# ---------------------------------------------------------------- commands
def cmd_check(a):
    from PIL import Image
    unet, vae, te, tok, sch = load_pipe(a.repo)
    ehs = prompt_embeds(te, tok, a.prompt)
    ab = alphas(sch); pt = getattr(sch.config, "prediction_type", "epsilon")
    src, box, (nw, nh), orig = load_image(a.image, SIZE)
    for t in [int(x) for x in a.timesteps.split(",")]:
        out = refine(Enc(vae), Unet(unet), Dec(vae), ehs, ab, pt, src, [t])
        res = to_pil(out).crop((box[0], box[1], box[0] + nw, box[1] + nh)).resize(orig, Image.LANCZOS)
        name = f"check_t{t}.jpg"; res.save(name, quality=94); print("wrote", name)
    print("Compare the files with your original. Lower t keeps more of your photo; higher t changes more.")


def export_onnx(mod, args, path, in_names, out_names):
    torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names, opset_version=17, dynamo=False, do_constant_folding=True)

def to_fp16(path):
    # onnxruntime's own converter (onnxconverter-common leaves mixed float/float16 nodes that browsers reject).
    import onnx
    from onnxruntime.transformers import float16
    m = onnx.load(path); m = float16.convert_float_to_float16(m, keep_io_types=True)
    del m.graph.value_info[:]  # stale type hints are the usual cause of "type does not match" errors
    onnx.save(m, path)
    import onnxruntime as ort  # must load cleanly, or the browser will refuse it too
    so = ort.SessionOptions(); so.log_severity_level = 4
    ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    print("  fp16 model passes the type check")

def cmd_export(a):
    os.makedirs(a.out, exist_ok=True)
    if a.selftest:
        unet, vae, ehs, sch = selftest_parts(); name = "selftest"
    else:
        unet, vae, te, tok, sch = load_pipe(a.repo); ehs = prompt_embeds(te, tok, a.prompt); name = a.repo.split("/")[-1]
    ab = alphas(sch); pt = getattr(sch.config, "prediction_type", "epsilon")
    ts = [int(x) for x in a.timesteps.split(",")]
    lat = SIZE // 8
    H = W = SIZE
    x = torch.randn(1, 3, H, W).clamp(-1, 1); z = torch.randn(1, 4, lat, lat)
    p = lambda f: os.path.join(a.out, f)
    print("exporting VAE encoder / decoder (fp32)…")
    export_onnx(Enc(vae).eval(), (x,), p("vae_encoder.onnx"), ["image"], ["latents"])
    export_onnx(Dec(vae).eval(), (z,), p("vae_decoder.onnx"), ["latents"], ["image"])
    print("exporting UNet…")
    export_onnx(Unet(unet).eval(), (z, torch.tensor([500.0]), ehs), p("unet.onnx"), ["sample", "timestep", "encoder_hidden_states"], ["out"])
    if not a.fp32:
        print("converting UNet to fp16 (halves the download)…"); to_fp16(p("unet.onnx"))
    ehs.numpy().astype("<f4").tofile(p("prompt_embeds.bin"))
    man = {
        "type": "refine", "name": name, "version": "1", "size": SIZE,
        "unet": "unet.onnx", "vaeEncoder": "vae_encoder.onnx", "vaeDecoder": "vae_decoder.onnx",
        "promptEmbeds": "prompt_embeds.bin", "promptDims": list(ehs.shape),
        "fp16": not a.fp32, "timesteps": ts, "alphasCumprod": [float(ab[t]) for t in ts], "predictionType": pt, "seed": 7,
    }
    json.dump(man, open(p("manifest.json"), "w"), indent=2)
    print("done. Files in", a.out)
    for f in sorted(os.listdir(a.out)):
        print(f"  {f}  {os.path.getsize(p(f)) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check"); c.add_argument("--image", required=True); c.add_argument("--repo", default=DEFAULT_REPO)
    c.add_argument("--prompt", default=DEFAULT_PROMPT); c.add_argument("--timesteps", default="300,500,700")
    e = sp.add_parser("export"); e.add_argument("--out", default="models/tryon"); e.add_argument("--repo", default=DEFAULT_REPO)
    e.add_argument("--prompt", default=DEFAULT_PROMPT); e.add_argument("--timesteps", default="500"); e.add_argument("--fp32", action="store_true")
    e.add_argument("--selftest", action="store_true", help="tiny random models, for testing the pipeline only")
    a = ap.parse_args(); {"check": cmd_check, "export": cmd_export}[a.cmd](a)
