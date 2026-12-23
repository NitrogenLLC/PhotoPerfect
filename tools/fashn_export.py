#!/usr/bin/env python3
"""Export FASHN VTON v1.5 (Apache-2.0) to fp16 ONNX for ONNX Runtime Web (WebGPU).

One ONNX graph = one network pass (one half of a classifier-free-guidance step):
    inputs : x[1,3,864,576] t[1] ca[1,3,864,576] garment[1,3,864,576] pose[1,1,864,576] gpose[1,1,864,576] cat[1](int64)
    output : v[1,3,864,576]
The browser calls it twice per step (once with the real inputs, once with zeros and cat=0) and mixes the results.
Attention is cut into query chunks so no single GPU buffer gets huge. Weights are written in ~400 MB shards.

  python tools/fashn_export.py --src fashn-vton-1.5/src/fashn_vton --weights weights/model.safetensors --out out
  python tools/fashn_export.py --selftest --out /tmp/fashn_selftest          (tiny random model, for checking the plumbing)
"""
import argparse, gc, importlib, json, math, os, sys, types
import numpy as np
import torch
from torch import nn


def load_mm(src):
    pkg = types.ModuleType("fashn_vton"); pkg.__path__ = [src]; sys.modules["fashn_vton"] = pkg
    try:
        import torchvision.transforms.functional  # noqa
    except Exception:  # only used by tensor_to_pil, which we never call
        tv = types.ModuleType("torchvision"); tf = types.ModuleType("torchvision.transforms"); ff = types.ModuleType("torchvision.transforms.functional")
        ff.to_pil_image = lambda *a, **k: None; tv.transforms = tf; tf.functional = ff
        sys.modules.update({"torchvision": tv, "torchvision.transforms": tf, "torchvision.transforms.functional": ff})
    return importlib.import_module("fashn_vton.tryon_mmdit"), importlib.import_module("fashn_vton.utils.sampling")


def patch(mm, chunk):
    def chunked(q, k, v):
        sc = 1.0 / math.sqrt(q.shape[-1]); kt = k.transpose(-1, -2); outs = []
        for qc in q.split(chunk, dim=2):
            outs.append(torch.softmax((qc * sc) @ kt, dim=-1) @ v)
        return torch.cat(outs, dim=2)
    mm._attn_processor = chunked
    if not getattr(mm.EmbedND, "_cached", False):          # rotary tables depend only on the fixed image size: bake them in as constants
        orig, cache = mm.EmbedND.forward, {}
        def fwd(self, ids):
            key = tuple(int(s) for s in ids.shape)
            if key not in cache: cache[key] = orig(self, ids).detach().float().clone()
            return cache[key]
        mm.EmbedND.forward = fwd; mm.EmbedND._cached = True
    mm.apply_conditional_dropout = lambda tensor, mask, null_tensor=None: tensor   # conditioning on/off is done by the caller


class Step(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x, t, ca, g, pp, gp, cat):
        return self.m(x, t, ca, g, pp, gp, garment_categories=cat)["x"]


def make_inputs(H, W, seed=0):
    r = np.random.RandomState(seed)
    def smooth(c):
        a = r.randn(c, H // 24 + 2, W // 24 + 2).astype(np.float32)
        a = torch.nn.functional.interpolate(torch.from_numpy(a)[None], size=(H, W), mode="bilinear", align_corners=False)
        return a.clamp(-1, 1)
    x = torch.randn(1, 3, H, W)
    return (x, torch.tensor([0.5]), smooth(3), smooth(3), smooth(1).abs() * 0.6, torch.zeros(1, 1, H, W), torch.tensor([1]))


def probe(model, inputs):
    """Largest values seen inside the network in full precision. fp16 overflows at 65504."""
    rows = []
    def hook(name):
        def f(mod, i, o):
            t = o[0] if isinstance(o, tuple) else o
            if torch.is_tensor(t): rows.append((float(t.abs().max()), name))
        return f
    hs = [m.register_forward_hook(hook(n)) for n, m in model.m.named_modules() if len(list(m.children())) == 0 or n.endswith(("blocks", "x_patch_mixer")) or "blocks." in n and n.count(".") == 1]
    with torch.no_grad(): out = model(*inputs)
    for h in hs: h.remove()
    rows.sort(reverse=True)
    print("\nLargest activations (fp16 limit is 65504):")
    for v, n in rows[:12]: print(f"  {v:12.1f}  {n}")
    worst = rows[0][0]
    print("  VERDICT:", "SAFE for fp16" if worst < 20000 else "RISKY for fp16 (values above 20000)" if worst < 65000 else "WILL OVERFLOW in fp16")
    return out, worst


def shard(model, out_dir, prefix, size_mb=400):
    """Write big tensors into numbered .data files and point the graph at them."""
    from onnx import TensorProto
    from onnx.external_data_helper import set_external_data
    lim, k, off, f = size_mb * 1048576, 0, 0, None
    names = []
    for t in model.graph.initializer:
        if t.data_location == TensorProto.EXTERNAL: raise SystemExit("unexpected external tensor")
        raw = t.raw_data if t.HasField("raw_data") else None
        if raw is None:
            from onnx import numpy_helper
            raw = numpy_helper.to_array(t).tobytes()
        if len(raw) < 65536:
            if not t.HasField("raw_data"): t.raw_data = raw
            continue
        if f is None or off + len(raw) > lim and off > 0:
            if f: f.close()
            name = f"{prefix}_{k}.data"; names.append(name); f = open(os.path.join(out_dir, name), "wb"); k += 1; off = 0
        pad = (-off) % 4096
        if pad: f.write(b"\0" * pad); off += pad
        f.write(raw); set_external_data(t, location=names[-1], offset=off, length=len(raw))
        t.ClearField("raw_data"); off += len(raw)
        for fld in ("float_data", "int32_data", "int64_data", "double_data"): t.ClearField(fld)
    if f: f.close()
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="fashn-vton-1.5/src/fashn_vton"); ap.add_argument("--weights", default="weights/model.safetensors")
    ap.add_argument("--out", default="out"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--chunk", type=int, default=1152)
    ap.add_argument("--no-probe", action="store_true"); ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mm, sm = load_mm(a.src); patch(mm, a.chunk)
    if a.selftest:
        torch.manual_seed(0)
        m = mm.TryOnModel(input_shape=(96, 48), hidden_size=256, n_heads=2, double_blocks_depth=1, single_blocks_depth=1, patch_mixer_depth=1)
        for p in m.parameters(): p.data.normal_(0, 0.05)
        H, W = 96, 48; a.chunk = 16; patch(mm, 16)
    else:
        from safetensors.torch import load_file
        m = mm.TryOnModel(); print(m.load_state_dict(load_file(a.weights)))
        H, W = m.input_shape
    m.eval(); step = Step(m).eval()
    inp = make_inputs(H, W)
    with torch.no_grad():
        ref = step(*inp)
        print("reference pass ok", tuple(ref.shape), "range", float(ref.min()), float(ref.max()))
    worst = None
    if not a.no_probe:
        _, worst = probe(step, inp)
    in_names = ["x", "t", "ca", "garment", "pose", "gpose", "cat"]
    p32 = os.path.join(a.out, "fp32_tmp", "step.onnx"); os.makedirs(os.path.dirname(p32), exist_ok=True)
    print("exporting graph…")
    with torch.no_grad():
        torch.onnx.export(step, inp, p32, input_names=in_names, output_names=["v"], opset_version=17, dynamo=False, do_constant_folding=True)
    np.save(os.path.join(a.out, "fp32_tmp", "ref_in.npy"), np.concatenate([i.flatten().float().numpy() for i in inp]))
    ref_np = ref.numpy(); del m, step; gc.collect()

    import onnx
    print("loading exported graph…")
    model = onnx.load(p32)
    if not a.fp32:
        from onnxruntime.transformers import float16 as f16
        block = list(getattr(f16, "DEFAULT_OP_BLOCK_LIST", [])) + ["ReduceMean", "Pow", "Sqrt", "Reciprocal"]
        print("converting to fp16…")
        try:
            model = f16.convert_float_to_float16(model, keep_io_types=True, op_block_list=block)
        except Exception as e:
            print("  retry without shape inference:", str(e)[:120]); model = onnx.load(p32)
            model = f16.convert_float_to_float16(model, keep_io_types=True, op_block_list=block, disable_shape_infer=True)
        del model.graph.value_info[:]
    names = shard(model, a.out, "fashn_unet")
    onnx.save(model, os.path.join(a.out, "fashn.onnx"))
    del model; gc.collect()

    print("checking the exported file loads…")
    import onnxruntime as ort
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(os.path.join(a.out, "fashn.onnx"), so, providers=["CPUExecutionProvider"])
    print("  loads OK")
    if a.selftest or os.environ.get("FASHN_CHECK_RUN"):
        feeds = {n: i.numpy() for n, i in zip(["x", "t", "ca", "garment", "pose", "gpose", "cat"], inp)}
        try:
            got = sess.run(None, feeds)[0]
            err = float(np.abs(got - ref_np).max()); print(f"  CPU run: max abs difference from the PyTorch result = {err:.4f} (result range {ref_np.min():.2f}..{ref_np.max():.2f})")
        except Exception as e:
            print("  CPU run not possible here:", str(e)[:200])
    import shutil; shutil.rmtree(os.path.join(a.out, "fp32_tmp"), ignore_errors=True)

    sch = [float(v) for v in sm.get_rf_schedule(30, 1.5)]
    man = {"type": "fashn-vton", "version": "1.5", "height": H, "width": W, "model": "fashn.onnx", "shards": names, "fp16": not a.fp32,
           "inputs": ["x", "t", "ca", "garment", "pose", "gpose", "cat"], "output": "v", "timeMu": 1.5, "maxActivation": worst}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    tot = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out))
    print(f"done. {len(names)} shard(s), {tot/1048576:.0f} MB total in {a.out}")


if __name__ == "__main__":
    main()
