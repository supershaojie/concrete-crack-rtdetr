"""B1 independent evaluation, native-resolution profiling and verified archives."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from b1_init import BASE_MODEL, MODEL, build_model
from c19_lif_v1_results import EVAL, POLICY, postprocess, verify_archive
from init_lif_down import require, sha256, write_json
from ultralytics import RTDETR
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.metrics import smooth
from ultralytics.utils.torch_utils import init_seeds


def counts(model, stages):
    def size(m):
        return sum(p.numel() for p in m.parameters())

    return dict(network=size(model), backbone=size(model.model[:stages]),
                per_node=[size(m) for m in model.model[:stages]],
                bn=[n for n, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)])


@torch.no_grad()
def complexity():
    import thop

    v = version("ultralytics-thop")
    require(v == thop.__version__ == "2.1.6", f"Expected ultralytics-thop 2.1.6, got {v}, {thop.__file__}")
    result = dict(thop=v, thop_path=thop.__file__, input=[1, 3, 640, 640], nc=1, precision="FP32",
                  scope="Fused, 2 x MACs. Functional ops such as star products, attention matmuls, "
                        "Haar arithmetic and grid_sample are not fully counted.")
    for key, end in (("B1", 5), ("C19_LIF", 8)):
        model = (build_model()[0] if key == "B1" else RTDETRDetectionModel(str(BASE_MODEL), nc=1, verbose=False))
        model.float().eval()
        before = counts(model, end)
        model.fuse(verbose=False)
        after = counts(model, end)
        require(f"model.{end + 12}.bn" in after["bn"], "LIF BN lost")
        macs, _ = thop.profile(model, inputs=(torch.randn(*result["input"]),), verbose=False)
        require(np.isfinite(macs) and macs > 0, "Invalid THOP result")
        result[key] = dict(unfused=before, fused=after, MACs=macs, GFLOPs=2 * macs / 1e9)
    return result


def selected_model(weights):
    detector = RTDETR(str(weights))
    model = detector.model
    spec = YAML.load(MODEL)
    require(type(model) is RTDETRDetectionModel and model.model[-1].nc == 1 and
            all(model.yaml[k] == spec[k] for k in ("backbone", "head")) and
            model.names == {0: "crack"}, "Unexpected checkpoint architecture/classes")
    return detector


def evaluate(weights, split, output, identity, device):
    """Use the archived corrected mask only for independent evaluation. Training Val stays native."""
    require(split in {"val", "test"}, "Invalid split")
    init_seeds(EVAL["seed"], deterministic=True)
    detector = selected_model(weights)
    expected = identity["inventory"][split]
    audit = dict(split=split, policy=POLICY, checkpoint_sha256=sha256(weights),
                 data_sha256=identity["data_sha256"], commit=identity["runtime"]["commit"],
                 selection="best.pt by training Val fitness", historical_mask_affected_images=0)
    seen = set()
    gt_count = 0
    data = identity["args"]["data"]

    class Validator(RTDETRValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            require(not self.training and self.args.split == split and
                    all(type(getattr(self.args, k)) is type(v) and getattr(self.args, k) == v
                        for k, v in EVAL.items()), "Independent evaluation settings changed")
            audit["settings"] = vars(self.args).copy()

        def postprocess(self, preds):
            raw = preds[0] if isinstance(preds, (list, tuple)) else preds
            require(raw.dtype == torch.float32 and raw.shape[1:] == (300, 5) and torch.isfinite(raw).all(),
                    "Invalid FP32 CBR predictions")
            selected, affected = postprocess(raw, self.args.imgsz, self.args.conf)
            audit["historical_mask_affected_images"] += affected
            return selected

        def update_metrics(self, preds, batch):
            nonlocal gt_count
            for f in batch["im_file"]:
                rel = Path(f).resolve().relative_to(Path(self.data["path"]).resolve()).as_posix()
                require(rel not in seen, f"Duplicate image {rel}")
                seen.add(rel)
            gt_count += len(batch["cls"])
            return super().update_metrics(preds, batch)

    metrics = detector.val(validator=Validator, data=data, split=split, device=device, **EVAL,
                           plots=True, save_json=False, save_txt=False, project=str(output), name="plots")
    fingerprint = hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest()
    require(len(seen) == expected["images"] and gt_count == expected["boxes"] and
            fingerprint == expected["split_paths_sha256"], "Evaluation coverage changed")
    require(sha256(weights) == audit["checkpoint_sha256"] and sha256(data) == audit["data_sha256"],
            "Checkpoint/data changed during evaluation")
    box = metrics.box
    ap = np.asarray(box.all_ap)
    require(ap.shape == (1, 10) and np.isfinite(ap).all(), "Invalid AP array")
    idx = smooth(box.f1_curve.mean(0), 0.1).argmax()
    audit.update(images=len(seen), boxes=gt_count, split_paths_sha256=fingerprint,
                 precision=float(box.mp), recall=float(box.mr), mAP50=float(box.map50),
                 AP75=float(ap[0, 5]), mAP50_95=float(box.map), AP50_to_95=ap[0].tolist(),
                 pr_source="ultralytics.utils.metrics.ap_per_class, this split's maximum smoothed mean F1",
                 pr_confidence=float(box.px[idx]), status="completed")
    write_json(output / "metrics.json", audit)
    return audit


@torch.inference_mode()
def speed(weights, device="cuda:0", warmup=20, repeats=100):
    model = selected_model(weights).model.float().eval().to(device).fuse(verbose=False)
    result = dict(checkpoint_sha256=sha256(weights), device=torch.cuda.get_device_name(device),
                  warmup=warmup, repeats=repeats, precision="FP32", imgsz=640, fused=True,
                  scope="Model forward on resident tensors. CUDA synchronized, no I/O or postprocessing.")
    for batch in (1, 16):
        images = torch.rand(batch, 3, 640, 640, device=device)
        for _ in range(warmup):
            model(images)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(images)
            if batch == 1:
                torch.cuda.synchronize(device)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        values = dict(batch=batch, seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        if batch == 1:
            values["mean_latency_ms"] = 1000 * elapsed / repeats
        else:
            values["images_per_second"] = batch * repeats / elapsed
        result[f"batch{batch}"] = values
        del images
    return result


def archive(destination, folders):
    """Exclusive creation, per-file hashes, full streaming read-back, external checksum."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest_file = Path(str(destination) + ".sha256")
    require(not digest_file.exists(), "Checksum exists")
    inventory = []
    with tarfile.open(destination, "x:gz") as tar:
        for prefix, folder in folders.items():
            for path in sorted(folder.rglob("*")):
                require(not path.is_symlink(), f"Symlink refused: {path}")
                if not path.is_file():
                    continue
                name = prefix + "/" + path.relative_to(folder).as_posix()
                inventory.append(dict(path=name, bytes=path.stat().st_size, sha256=sha256(path)))
                tar.add(path, arcname=name, recursive=False)
        payload = json.dumps(inventory, indent=2).encode()
        member = tarfile.TarInfo("MANIFEST.json")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    require(verify_archive(destination) == inventory, "Archive verification failed")
    with digest_file.open("x", encoding="utf-8") as f:
        f.write(f"{sha256(destination)}  {destination.name}\n")
    return destination
