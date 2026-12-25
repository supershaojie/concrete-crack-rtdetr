"""CPU-only smoke for independent Val, the offline loader and archive checks on synthetic images."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from PIL import Image

from b1_data import read_only, recipe
from b1_init import build_model
from b1_results import EVAL, POLICY, archive, evaluate
from c19_lif_v1_results import postprocess, verify_archive
from init_lif_down import require, sha256


def check_results():
    # Scores intentionally cross the mask out of order.
    queries = torch.zeros(1, 3, 5)
    queries[0, :, 4] = torch.tensor([0., 0.2, 0.9])
    selected, affected = postprocess(queries, 640, EVAL["conf"])
    require(affected == 1 and torch.equal(selected[0]["conf"], torch.tensor([0.9, 0.2])), "Mask drift")

    with TemporaryDirectory(prefix="b1_fixture_") as tmp, read_only():
        root = Path(tmp)
        image = root / "images/val/synthetic.png"
        label = root / "labels/val/synthetic.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(42).integers(0, 256, (91, 135, 3), dtype=np.uint8)).save(image)
        label.write_text("0 0.5 0.5 0.4 0.3\n")
        data = root / "synthetic.yaml"
        data.write_text(yaml.safe_dump(dict(path=str(root), names={0: "crack"}, train="images/train", val="images/val")))
        args, _ = recipe(root, data, "cpu")
        require(len(args) == 109 and not args["pretrained"], "Recipe drift")
        model, _ = build_model()
        temp_weights = root / "probe.pt"
        torch.save(dict(model=model, train_args=dict(task="detect"), epoch=-1), temp_weights)
        split = dict(images=1, boxes=1, split_paths_sha256=hashlib.sha256(b"images/val/synthetic.png").hexdigest())
        identity = dict(args=args, data_sha256=sha256(data), runtime=dict(commit="fixture"), inventory=dict(val=split))
        out = root / "report"
        out.mkdir()
        report = evaluate(temp_weights, "val", out, identity, "cpu")
        require(report["policy"] == POLICY and report["images"] == 1 and not list(root.rglob("*.cache")),
                "Independent evaluation/cache isolation failed")
        path = archive(root / "sample.tar.gz", {"val": out})
        require(any(r["path"] == "val/metrics.json" for r in verify_archive(path)), "Missing report")
        try:
            archive(path, {"val": out})
        except (RuntimeError, FileExistsError):
            pass
        else:
            raise RuntimeError("Archive overwrite permitted")
