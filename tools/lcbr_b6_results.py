"""B6 independent validation, forward-only timing and verified local archives."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from c19_lif_v1_diagnostic import atomic_json
from c19_lif_v1_results import EVAL, POLICY, image_record, postprocess
from init_c19_lif_v1 import ROOT, require, sha256
from lcbr_b6_data import EXPECTED
from lcbr_b6_init import MODEL_YAML, verify_student
import ultralytics
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils.metrics import smooth
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import init_seeds, select_device


def _start(weights: Path, out: Path, device: str):
    require(weights.name == "best.pt" and weights.is_file() and not weights.is_symlink(),
            "Use the verified B6 best.pt for inference")
    out.mkdir(exist_ok=True, parents=True)
    require(not any(out.iterdir()), f"Preserve previous results in {out}")
    target = select_device(device)
    init_seeds(EVAL["seed"], deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    info = dict(commit=commit, detector="B6 EfficientFormerV2-S0 ×0.75", channels=[24, 40, 72, 136],
                model_yaml_sha256=sha256(MODEL_YAML), python=sys.version, executable=sys.executable,
                torch=str(torch.__version__),
                ultralytics=ultralytics.__file__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None)
    report = dict(status="failed", runtime=info, checkpoint=str(weights), checkpoint_sha256=sha256(weights),
                  device=str(target), precision_mode="FP32", seed=EVAL["seed"],
                  cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    # Open the selected local checkpoint directly. Asset resolution strips apostrophes
    # from some Windows paths and can trigger an unintended network lookup.
    checkpoint = torch_load(weights, map_location="cpu")
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    verify_student(model)
    require(model.names == {0: "crack"}, "Expected single class crack")
    return model, target, report


def evaluate(weights: Path, data: Path, split: str, out: Path, device: str) -> dict:
    """Caller gates Test on a frozen Val selection and checks the original split inventory."""
    require(data.is_file() and split in ("val", "test"), "Expected existing data YAML and val/test")
    settings = dict(EVAL, data=str(data), split=split, device=device, cache=False, plots=True,
                    save_json=False, save_txt=False, project=str(out.resolve()), name="plots", exist_ok=False)
    expected = EXPECTED[split]
    model, _, report = _start(weights, out, device)
    report.update(split=split, policy=POLICY, settings=settings, data_sha256=sha256(data),
                  boxes="final decoder layer with CBR refinement",
                  selection="Training Val fitness selects best.pt. Independent split metrics do not update it.",
                  precision_recall_policy=f"{split} ap_per_class at IoU 0.50, argmax smooth(mean F1, 0.1)",
                  images=0, ground_truth=0, predictions=0, metric_predictions=0, historical_mask_affected_images=0)
    stream_path = out / "predictions_gt.jsonl.gz"
    seen = set()

    class Validator(RTDETRValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            require(not self.training and self.args.split == split and self.data["names"] == {0: "crack"},
                    "Expected independent evaluation on the selected crack split")
            actual = vars(self.args).copy()
            require(all(type(actual[k]) is type(v) and actual[k] == v for k, v in EVAL.items()),
                    "Effective evaluation settings changed")
            files = self.dataloader.dataset.im_files
            root = Path(self.data["path"]).resolve()
            self.expected = {Path(p).resolve().relative_to(root).as_posix() for p in files}
            require(len(self.expected) == len(files) > 0, "Empty or duplicate image paths")
            digest = hashlib.sha256("\n".join(sorted(self.expected)).encode()).hexdigest()
            require(len(files) == expected["images"] and digest == expected["split_paths_sha256"],
                    f"Effective {split} file list differs from the frozen inventory")
            report.update(actual_settings=actual, expected_images=len(files), split_paths_sha256=digest,
                          label_inventory_sha256=expected["label_inventory_sha256"])

        def postprocess(self, preds):
            # The original RT-DETR validator masks sorted predictions with unsorted scores.
            # Share the corrected implementation and per-image format with C19.
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            require(raw.dtype == torch.float32 and raw.shape[1:] == (300, 5) and torch.isfinite(raw).all(),
                    "Expected 300 finite FP32 crack queries")
            selected, affected = postprocess(raw, self.args.imgsz, self.args.conf)
            self.full, _ = postprocess(raw, self.args.imgsz, -float("inf"))
            report["historical_mask_affected_images"] += affected
            return selected

        def update_metrics(self, preds, batch):
            for i, all_queries in enumerate(self.full):
                require(len(all_queries["conf"]) == 300, "Missing or invalid queries")
                row = image_record(all_queries, self._prepare_batch(i, batch), self.data["path"], self.args.conf)
                require(row["image"] not in seen, "Duplicate evaluation image")
                seen.add(row["image"])
                report["images"] += 1
                report["ground_truth"] += len(row["ground_truth"])
                report["predictions"] += len(row["predictions"])
                report["metric_predictions"] += len(preds[i]["conf"])
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            del self.full
            super().update_metrics(preds, batch)

        def finalize_metrics(self):
            require(seen == self.expected and report["ground_truth"] == expected["boxes"],
                    "Incomplete split or GT count differs from the archive")
            super().finalize_metrics()

    try:
        resolved = check_det_dataset(str(data), autodownload=False)
        require(resolved["names"] == {0: "crack"} and resolved.get(split), "Wrong dataset or split")
        with gzip.open(stream_path, "xt", encoding="utf-8") as stream:
            validator = Validator(args=dict(task="detect", mode="val", model=str(weights), **settings))
            validator(model=model)
            metrics = validator.metrics
        box = metrics.box
        ap = np.asarray(box.all_ap)
        require(ap.shape == (1, 10) and np.isfinite(ap).all(), "Unexpected or nonfinite AP")
        i = int(smooth(box.f1_curve.mean(0), 0.1).argmax())
        require(box.mp == box.p_curve[0, i] and box.mr == box.r_curve[0, i] and box.f1[0] == box.f1_curve[0, i],
                "P/R/F1 working point changed")
        require(sha256(weights) == report["checkpoint_sha256"] and sha256(data) == report["data_sha256"],
                "Checkpoint or data YAML changed during evaluation")
        report.update(status="completed", precision=float(box.mp), recall=float(box.mr),
                      F1=float(box.f1[0]), f1_index=i, f1_confidence=float(box.px[i]), mAP50=float(box.map50),
                      AP75=float(ap[0, 5]), mAP50_95=float(box.map), ap_by_class=ap.tolist(),
                      ap_iou_thresholds=[round(0.50 + j * 0.05, 2) for j in range(10)],
                      speed_ms_per_image=metrics.speed, predictions_gt_sha256=sha256(stream_path), export_complete=True)
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        raise
    finally:
        atomic_json(out / "metrics.json", report)
    return report


def _compute_pids(device):
    """Sample competing compute contexts outside timed sections. Container PIDs may differ from host PIDs."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-i", str(device), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
        return sorted({int(p) for p in output.split()})
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@torch.inference_mode()
def benchmark(weights: Path, out: Path, device: str) -> dict:
    """Time a fused detector on resident tensors. Includes decoder. No transfer or external pre/postprocessing."""
    model, target, report = _start(weights, out, device)
    cuda = target.type == "cuda"
    warmup, iterations = 20, 100
    report.update(warmup_batches=warmup, measured_batches=iterations, imgsz=640, results=[],
                  scope="fused eval forward only, resident synthetic uniform RGB tensors",
                  synchronization="CUDA after warmup, each batch-1 pass and full batch-16 loop" if cuda else "CPU sync")

    def sync():
        if cuda:
            torch.cuda.synchronize(target)

    try:
        model = model.fuse(verbose=False).to(target)
        require(not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.model[0].modules())
                and not hasattr(model.model[4], "bn") and hasattr(model.model[16], "bn")
                and sum(p.numel() for p in model.parameters()) == 10_793_029, "Unexpected B6 fusion")
        snapshots = []
        report.update(compute_pid_samples=snapshots, local_pid=os.getpid(), requested_device=str(device))
        for batch in (1, 16):
            x = torch.rand(batch, 3, 640, 640, dtype=torch.float32, device=target)
            for _ in range(warmup):
                preds = model(x)[0]
            require(preds.shape == (batch, 300, 5) and preds.dtype == torch.float32 and torch.isfinite(preds).all(),
                    "Unexpected FP32 warmup results")
            del preds
            sync()
            if cuda:
                snapshots.append(_compute_pids(device))
                torch.cuda.reset_peak_memory_stats(target)
            samples = []
            start = perf_counter()
            for _ in range(iterations):
                if batch == 1:
                    tick = perf_counter()
                model(x)
                if batch == 1:
                    sync()
                    samples.append(1000 * (perf_counter() - tick))
            sync()
            elapsed = perf_counter() - start
            if cuda:
                snapshots.append(_compute_pids(device))
            row = dict(batch=batch, elapsed_s=elapsed,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(target) if cuda else None,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(target) if cuda else None)
            if batch == 1:
                row.update(latency_ms=float(np.mean(samples)), p50_ms=float(np.median(samples)),
                           p95_ms=float(np.percentile(samples, 95)))
            else:
                row.update(throughput_images_per_s=batch * iterations / elapsed)
            report["results"].append(row)
            del x
        require(sha256(weights) == report["checkpoint_sha256"], "Checkpoint changed during timing")
        # Only the caller knows whether this was scheduled in a dedicated timing window.
        if not cuda or any(pids and len(pids) > 1 for pids in snapshots):
            report["timing_scope"] = "connectivity_only"
        elif not all(pids == [os.getpid()] for pids in snapshots):
            report["timing_scope"] = "verify_gpu_exclusivity"
        else:
            report["timing_scope"] = "no_other_compute_pid_observed"
        report["status"] = "completed"
    except BaseException as error:
        report.update(error=repr(error))
        raise
    finally:
        atomic_json(out / "speed.json", report)
    return report


def _artifact(path: Path) -> bool:
    """Only generated run evidence. Exclude dataset files, settings, caches and sample images."""
    name = path.name.lower()
    if name.endswith(".log"):
        return name.startswith(("preflight_", "train_", "resume_", "val_", "test_", "complexity_", "speed_"))
    return name in {
        "best.pt", "last.pt", "results.csv", "args.yaml", "actual_train_args.yaml", "predictions_gt.jsonl.gz",
        "gate.json", "state.json", "checkpoint.json", "initialization.json", "checks.json", "complexity.json",
        "capacity.json", "plan.json", "launch.json", "setup.json", "metrics.json", "speed.json",
        "terminal.json", "recipe_diff.json", "dataset_inventory.json", "environment.json", "exit_code.json",
        "results.png", "boxpr_curve.png", "boxp_curve.png", "boxr_curve.png", "boxf1_curve.png",
        "confusion_matrix.png", "confusion_matrix_normalized.png",
    }


def _sources() -> dict[str, Path]:
    """Only B6 files and protected reference code. Never include a checkout, credentials or runtime settings."""
    module = ROOT / "ultralytics-main/ultralytics/nn"
    files = [
        MODEL_YAML, ROOT / "docs/licenses/EfficientFormer-LICENSE.txt", module / "tasks.py", module / "modules/__init__.py",
        module / "modules/efficientformerv2_s0.py", module / "modules/cbr.py", module / "modules/lif_down.py",
        ROOT / "docs/c19_lif_v1/resolved_formal_config.yaml", ROOT / "tools/c19_lif_v1_results.py",
    ]
    # The server verifies a clean commit before calling package. Limit discovery to tracked files.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "tools/*lcbr_b6*.py", "tools/*lcbr_b6*.sh",
         "docs/LCBR_B6*"],
        cwd=ROOT,
    ).decode().split("\0")
    files.extend(ROOT / name for name in tracked if name)
    require(all(p.is_file() and not p.is_symlink() for p in files), "Incomplete B6 source record")
    return {"source/" + p.relative_to(ROOT).as_posix(): p for p in files}


def package(destination: Path, sources: dict[str, Path]) -> Path:
    """Archive only caller-selected experiment outputs and verify all members before atomic publication."""
    sidecar = destination.with_name(destination.name + ".sha256")
    partial = destination.with_name(destination.name + ".partial")
    require(destination.suffix == ".zip" and not any(os.path.lexists(p) for p in (destination, sidecar, partial)),
            "Expected a fresh ZIP and sidecar path")
    files = {}
    for prefix, root in sources.items():
        require(prefix and all(c.isalnum() or c in "_-." for c in prefix)
                and not prefix.startswith(".") and prefix.casefold() != "source",
                "Expected a safe top-level name")
        require(not root.is_symlink() and root.exists(), f"Invalid archive source {root}")
        require(not destination.resolve().is_relative_to(root.resolve()), "Archive inside source tree")
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            rel = path.relative_to(root)
            if any(p.startswith((".", "attempt_")) or p.lower() in {"cache", "datasets", "labels", "images", "__pycache__"}
                   for p in rel.parts):
                continue
            require(not path.is_symlink(), f"Unexpected symlink in experiment outputs {path}")
            if not path.is_file() or not _artifact(path):
                continue
            name = (Path(prefix) / (rel if root.is_dir() else path.name)).as_posix()
            require("\\" not in name and ":" not in name and "\n" not in name, "Unsafe archive entry")
            files[name] = path
    require(files, "Empty archive inventory")
    files.update(_sources())
    require(len({n.casefold() for n in (*files, "MANIFEST.json", "PACKAGE.json")}) == len(files) + 2,
            "Ambiguous archive inventory")
    # Only the verified, published split directories constitute independent evaluation evidence.
    ref = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    package_info = dict(
        commit=ref, repository="https://github.com/supershaojie/concrete-crack-rtdetr",
        detector="B6 EfficientFormerV2-S0 ×0.75", channels=[24, 40, 72, 136],
        evaluations={s: "included" if f"metadata/{s}/metrics.json" in files else "not_run" for s in ("val", "test")},
        scope="Existing run evidence and B6 source files only. No evaluation is initiated during packaging.",
    )
    summary = json.dumps(package_info, ensure_ascii=False, indent=2).encode("utf-8")
    manifest = {n: dict(sha256=sha256(p), bytes=p.stat().st_size) for n, p in files.items()}
    manifest["PACKAGE.json"] = dict(sha256=hashlib.sha256(summary).hexdigest(), bytes=len(summary))
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(partial, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("PACKAGE.json", summary)
        archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with ZipFile(partial) as archive:
        require(archive.namelist() == [*manifest, "MANIFEST.json"] and json.loads(archive.read("MANIFEST.json")) == manifest,
                "Archive inventory mismatch")
        for name, row in manifest.items():
            h = hashlib.sha256()
            with archive.open(name) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            require(archive.getinfo(name).file_size == row["bytes"] and h.hexdigest() == row["sha256"],
                    f"Changed archive member {name}")
    os.link(partial, destination)
    partial.unlink()
    with sidecar.open("x", encoding="utf-8") as f:
        f.write(f"{sha256(destination)}  {destination.name}\n")
    require(sidecar.read_text(encoding="utf-8").split()[0] == sha256(destination), "ZIP digest mismatch")
    return destination
