"""Generate frozen train_core-only reference prototypes for PCBInputValidator.

Strictly uses `train_core` via `load_dev_partition_csv` (never accesses `val_normal`,
`dev_validation`, or `final_test`) and the packaged frozen ResNet18 ImageNet weights.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from circuitsentry.data.splits import load_dev_partition_csv  # noqa: E402
from circuitsentry.preprocessing.patchcore import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

WEIGHTS_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "model_release"
    / "circuitsentry_v1"
    / "backbone"
    / "resnet18_imagenet1k_v1.pth"
)
OUTPUT_PATH = SRC_ROOT / "circuitsentry" / "inference" / "pcb_domain_profiles.json"
SPLIT_DIR = Path("data/splits/derived/phase_1c")
CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")


def _extract_avgpool_embedding(model: torch.nn.Module, rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    x = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        pooled = model.avgpool(x).flatten()
        emb = pooled / (pooled.norm() + 1e-8)
    return emb.cpu().numpy().astype(np.float32)


def main() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Frozen backbone weights not found: {WEIGHTS_PATH}")
    weights_sha256 = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()

    model = resnet18(weights=None)
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    train_df = load_dev_partition_csv(PROJECT_ROOT, SPLIT_DIR, "train_core", list(CATEGORIES))

    profiles: dict[str, dict[str, object]] = {}
    for cat in CATEGORIES:
        sub = train_df[train_df["category"] == cat].reset_index(drop=True)
        e0_list: list[np.ndarray] = []
        e90_list: list[np.ndarray] = []
        for _, row in sub.iterrows():
            img_path = PROJECT_ROOT / str(row["relative_image_path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"Unable to read image: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            e0_list.append(_extract_avgpool_embedding(model, rgb))
            e90_list.append(_extract_avgpool_embedding(model, cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)))

        mu0 = np.mean(np.stack(e0_list, axis=0), axis=0)
        mu0 = (mu0 / (np.linalg.norm(mu0) + 1e-8)).astype(np.float32)
        mu90 = np.mean(np.stack(e90_list, axis=0), axis=0)
        mu90 = (mu90 / (np.linalg.norm(mu90) + 1e-8)).astype(np.float32)

        profiles[cat] = {
            "sample_count": int(len(sub)),
            "proto_0": [round(float(v), 7) for v in mu0.tolist()],
            "proto_90": [round(float(v), 7) for v in mu90.tolist()],
        }
        print(f"Built train_core profile for {cat}: {len(sub)} images")

    payload = {
        "schema_version": "1.0.0",
        "source_partition": "train_core",
        "backbone": "resnet18",
        "backbone_weights_sha256": weights_sha256,
        "embedding_dim": 512,
        "categories": profiles,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
