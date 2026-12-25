"""B2 archive contracts and single-process read-only data access."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from lcbr_b2_init import MODEL_YAML, ROOT, require
from c19_lif_v1_data import dataset_inventory
from ultralytics.data import dataset, utils
from ultralytics.utils import YAML

EXPERIMENT = "lcbr_b2_fasternet_t0_v1_e200_b16_seed42"
ARCHIVE = ROOT / "docs/c19_lif_v1"
EXPECTED = {
    "train": dict(images=6048, boxes=45573,
                  split_paths_sha256="dc649b74f626d6fc6411fa55143f16d26562482cc838688529f215066b5f6c77",
                  label_inventory_sha256="9670978ddfb70e47e0805a04cd6160f72d86d3f82a0c06158a865de966e2267d"),
    "val": dict(images=1728, boxes=12840,
                split_paths_sha256="ced5eb266b3447cd74f2975cbc6daf48c5ae5b1324390aab2bce0c4e0a13cf03",
                label_inventory_sha256="0acca604d6d32e06cc7761947774529c97deee724a6cd0eaed910d05a29c61fd"),
    "test": dict(images=864, boxes=6663,
                 split_paths_sha256="ec02d70a082a61552c7851ce22ea9187608f7aa5641f627e59dcdf4d8b349184",
                 label_inventory_sha256="1fd97357e0928f316204804936136c0250a4b0d8d14157c8e9e6ab56b9c92c51"),
}


def differences(expected, actual):
    return {k: [v, actual.get(k)] for k, v in expected.items()
            if type(actual.get(k)) is not type(v) or actual.get(k) != v}


def recipe(run, data, device):
    original = YAML.load(ARCHIVE / "resolved_formal_config.yaml")
    c2 = YAML.load(ARCHIVE / "c2_args.yaml")
    reference = json.loads((ARCHIVE / "recipe_diff.json").read_text(encoding="utf-8"))
    for name, cfg in (("C2", c2), ("pair", original)):
        archived = {r["field"]: r[name] for r in reference}
        require(archived.keys() == cfg.keys() and not differences(archived, cfg), f"Archived {name} recipe changed")
    # Only the historical checkpoint path changed between the committed plan and the actual gate-fix run.
    original["model"] = original["model"].replace("c19-lif-v1/weights", "c19-lif-v1-gatefix/weights")
    require(run.name == EXPERIMENT, "Run ID changed")
    args = dict(original, model=str(MODEL_YAML), pretrained=False, name=EXPERIMENT, device=device,
                data=str(data), project=str(run.parent), save_dir=str(run))
    return args, differences(original, args)


def check_data(data):
    cfg = YAML.load(data)
    expected = YAML.load(ARCHIVE / "c2_data.yaml")
    root = Path(cfg["path"])
    require(root.is_absolute() and root.is_dir(), f"Use an absolute existing crack_det root: {root}")
    expected["path"] = str(cfg["path"])
    require(cfg == expected, f"Expected original crack split layout and class 0: {expected}, found {cfg}")
    inventory = dataset_inventory(root)
    errors = {s: differences(want, inventory[s]) for s, want in EXPECTED.items() if inventory[s] != want}
    require(not errors, f"Dataset mismatch [archive, actual]: {errors}")
    # Ultralytics may use or unlink .npy files even with cache=False.
    for split in EXPECTED:
        images = root / "images" / split
        extra = next((p for p in images.rglob("*") if p.is_file() and
                      p.suffix.lower().lstrip(".") in (set(utils.IMG_FORMATS) | {"npy"}) - {"jpg"}), None)
        require(extra is None, f"Unexpected image/cache outside verified JPG inventory: {extra}")
    return root, inventory


@contextmanager
def read_only_data():
    """Scope to one CLI process. Scan labels in memory. Never trust a shared .cache or repair a JPEG."""
    verify = dataset.verify_image_label

    def safe_verify(row):
        with open(row[0], "rb") as stream:
            stream.seek(-2, 2)
            require(stream.read() == b"\xff\xd9", f"JPEG would require repair: {row[0]}")
        result = verify(row)
        require(result[0] is not None, f"Invalid image or label: {row[0]} {result[-1]}")
        return result

    def no_disk_cache(prefix, path, values, version):
        values["version"] = version  # consumed by YOLODataset.get_labels even without serialization

    with patch.object(dataset, "load_dataset_cache_file", side_effect=FileNotFoundError), \
         patch.object(dataset, "save_dataset_cache_file", no_disk_cache), \
         patch.object(dataset, "verify_image_label", safe_verify), \
         patch.object(utils, "check_font", return_value=None), \
         patch("ultralytics.utils.plotting.check_font", return_value=None), \
         patch("ultralytics.utils.downloads.attempt_download_asset", lambda f: str(Path(f).resolve(strict=True))):
        yield
