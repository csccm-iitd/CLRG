"""Single-GPU pre-flight for Priming post-training (run before submitting the 8-GPU job).

Does one production rank's work without torch.distributed: 2 of the 16 classes per update
(64 generated + 64 reference samples and 128 real images each), from the released B-160 prime,
with the recipe's compiled generator and fast encoders. Checks the pinned init checkpoint,
the six diagnostic encoders, the converted matching encoders and their calibration, the data
stream, two optimizer updates, and the peak memory.

Usage (third_party/priming as cwd):
    python ../../experiments/backbone/preflight_priming.py --config configs/posttrain/b160_fast_seed2.yaml \
        --data-path R/data/imagenet --hf-home R/assets/huggingface --torch-home R/assets/torch
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
from utils.paths import ROOT, configure_environment  # noqa: E402

RANK_CLASSES = 2  # 16 global classes / 8 ranks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--data-path", required=True)
    p.add_argument("--hf-home", required=True); p.add_argument("--torch-home", required=True)
    p.add_argument("--steps", type=int, default=2)
    a = p.parse_args()
    hf_home, torch_home = configure_environment(Path(tempfile.mkdtemp()), phase="preflight",
                                                hf_home=a.hf_home, torch_home=a.torch_home)
    import torch
    from data.imagenet import ClasswiseOTStream, RealImages
    from posttrain import load_config, make_matcher, make_model, optimizer_step, train_step
    from utils.files import sha256
    from utils.posttrain_assets import evaluation_assets
    from utils.posttrain_checkpoint import initialize_posttraining
    from utils.random import seed_all

    config = load_config(a.config)
    config["data"]["data_path"] = a.data_path
    print("config ok: seed", config["train"]["seed"], "matching seed", config["matching"]["seed"], flush=True)

    ckpt = Path(config["initialization"]["checkpoint"])
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    release = json.loads((ROOT / "old/checkpoints/pretraining_manifest.json").read_text())["priming_b_160"]
    assert (ckpt.stat().st_size, sha256(ckpt)) == (release["checkpoint_bytes"], release["checkpoint_sha256"]), \
        "init checkpoint differs from the pinned release"
    print("init checkpoint sha256 ok", flush=True)

    weights = evaluation_assets(config["evaluation"], hf_home=hf_home, torch_home=torch_home)
    print(f"diagnostic encoders ok ({len(weights)})", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.cache_size_limit = 128
    seed_all(config["train"]["seed"])
    model = make_model(config)
    m = config["matching"]
    matcher = make_matcher(config["data"]["encoder_cache"], stack=m["stack"], microbatch=m["microbatch"],
        hf_home=hf_home, torch_home=torch_home, mae_bf16_channels_last=m.get("mae_bf16_channels_last", False),
        compile_encoders=m.get("compile_encoders", False), kind=m["kind"], coefficient=m["coefficient"],
        global_classes=RANK_CLASSES, samples=m["samples_per_class"], references=m["real_references_per_class"],
        epsilon_mixture=m["epsilon_mixture"], iterations=m["num_iterations"], tolerance=m["tolerance"])
    reference = RealImages(config["data"]["encoder_cache"], config["data"]["data_path"],
                           workers=config["data"]["reference_workers"])
    reference.validate_calibration(matcher.encoder.calibration)
    print("matching encoders + calibration ok", flush=True)
    stream = ClasswiseOTStream(class_counts=reference.class_counts, rank=0, world_size=1, device="cuda",
        seed=m["seed"], global_classes_per_step=RANK_CLASSES, samples_per_class=m["samples_per_class"],
        real_references_per_class=m["real_references_per_class"])
    optimizer, ema = initialize_posttraining(model, str(ckpt), config["optimizer"], config=config)
    print("init weights loaded", flush=True)
    if config["train"]["compile"]:
        model.net.compile(fullgraph=True)
    timers = {}

    def timed(name, fn):     # wall time per component, synchronised, accumulated per update
        def wrap(*args, **kw):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = fn(*args, **kw)
            torch.cuda.synchronize(); timers[name] = timers.get(name, 0) + time.perf_counter() - t
            return out
        return wrap
    reference.fetch = timed("real_fetch", reference.fetch)
    model.sample_images_with_grad = timed("generator_fwd", model.sample_images_with_grad)
    matcher.forward = timed("matching_fwd", matcher.forward)
    try:
        for step in range(a.steps):
            t0 = time.perf_counter()
            model.train()
            loss, _ = train_step(model, matcher, reference, stream, config["sampling"])
            # warmup starts at lr 0; use step 125 so the update actually moves the weights
            norm, lr = optimizer_step(model, optimizer, ema, 125, learning_rate=config["optimizer"]["lr"],
                                      warmup_steps=config["optimizer"]["warmup_steps"],
                                      grad_clip=config["optimizer"]["grad_clip"])
            torch.cuda.synchronize()
            assert torch.isfinite(loss), "nonfinite loss"
            print("  components (s):", {k: round(v, 2) for k, v in timers.items()}, flush=True); timers.clear()
            print(f"step {step}: loss {float(loss):.5g} grad_norm {float(norm):.4g} lr {lr:.2g} "
                  f"{time.perf_counter() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
    finally:
        reference.close()
    print("PREFLIGHT_OK", flush=True)


if __name__ == "__main__":
    main()
