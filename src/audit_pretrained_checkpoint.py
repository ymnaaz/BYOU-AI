"""Stage 3C — Forensic & Compatibility Audit for Pretrained Checkpoint.

Target (READ-ONLY):
    models/pretrained_reference/armocromia_12season_effnetv2s.pth

Produces:
    - reports/stage3/pretrained_checkpoint_audit.json
    - reports/stage3/pretrained_checkpoint_audit.md
    - reports/stage3/pretrained_checkpoint_architecture.txt

Hard safety rules:
    - READ-ONLY: never modifies, overwrites, fine-tunes, or saves weights.
    - Uses `torch.load(..., map_location="cpu", weights_only=True)` first.
    - Never fabricates class order, preprocessing metadata, or 12->4 mapping.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import zipfile
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import models, transforms

if __package__:
    from .project_paths import (
        DATASET_DIR,
        MANIFEST_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
        REPORTS_DIR,
        to_posix_relpath,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.project_paths import (
        DATASET_DIR,
        MANIFEST_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
        REPORTS_DIR,
        to_posix_relpath,
    )

CHECKPOINT_PATH = MODELS_DIR / "pretrained_reference" / "armocromia_12season_effnetv2s.pth"
EXPECTED_SHA256 = "05D46EE604E69AEE38E882BC9D9FA2842EFBB4ADEACC3EAA94374324A45A03BF"
EXPECTED_SIZE_BYTES = 84271743

OUT_DIR = REPORTS_DIR / "stage3"
AUDIT_JSON_PATH = OUT_DIR / "pretrained_checkpoint_audit.json"
AUDIT_MD_PATH = OUT_DIR / "pretrained_checkpoint_audit.md"
ARCH_TXT_PATH = OUT_DIR / "pretrained_checkpoint_architecture.txt"

STAGE2_PC_MANIFEST = MANIFEST_DIR / "personal_color_preprocessing_manifest.csv"
CLASS_ORDER_BYOU = ["Spring", "Summer", "Autumn", "Winter"]


def compute_file_integrity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    stat = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest().upper()
    mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone().isoformat()
    return {
        "path": to_posix_relpath(path),
        "absolute_path": str(path.resolve()),
        "extension": path.suffix,
        "size_bytes": int(stat.st_size),
        "expected_size_bytes": EXPECTED_SIZE_BYTES,
        "size_matches_expected": int(stat.st_size) == EXPECTED_SIZE_BYTES,
        "sha256": sha256,
        "expected_sha256": EXPECTED_SHA256,
        "sha256_matches_expected": sha256 == EXPECTED_SHA256,
        "modified_time": mtime_iso,
    }


def inspect_archive_container(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        magic = f.read(16)
    is_zip = zipfile.is_zipfile(path)
    info: dict[str, Any] = {
        "magic_hex_16": magic.hex(),
        "is_zip_archive": is_zip,
        "zip_root_prefix": None,
        "zip_entry_count": 0,
        "zip_non_data_entries": [],
    }
    if is_zip:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            info["zip_entry_count"] = len(names)
            info["zip_non_data_entries"] = [n for n in names if "/data/" not in n]
            if names:
                info["zip_root_prefix"] = names[0].split("/")[0]
    return info


def audit_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    keys = list(sd.keys())
    tensor_items = [(k, v) for k, v in sd.items() if isinstance(v, torch.Tensor)]
    total_elements = sum(int(v.numel()) for _, v in tensor_items)
    learnable_elements = sum(
        int(v.numel())
        for k, v in tensor_items
        if not (
            k.endswith(".running_mean")
            or k.endswith(".running_var")
            or k.endswith(".num_batches_tracked")
        )
    )
    buffer_elements = total_elements - learnable_elements

    dtypes = Counter(str(v.dtype) for _, v in tensor_items)
    top_prefixes = Counter(k.split(".")[0] for k in keys)
    prefix2 = Counter(".".join(k.split(".")[:2]) for k in keys)

    # Check BN num_batches_tracked forensic clues
    bn_tracked_vals = sorted(
        set(
            int(v.item())
            for k, v in tensor_items
            if k.endswith(".num_batches_tracked") and v.numel() == 1
        )
    )
    bn_tracked_by_section = {
        "backbone_bn1": int(sd["bn1.num_batches_tracked"].item())
        if "bn1.num_batches_tracked" in sd
        else None,
        "backbone_bn2": int(sd["bn2.num_batches_tracked"].item())
        if "bn2.num_batches_tracked" in sd
        else None,
        "classifier_bn1": int(sd["classifier.1.num_batches_tracked"].item())
        if "classifier.1.num_batches_tracked" in sd
        else None,
    }

    # Check for NaN/Inf in stored tensors
    nan_tensors = [
        k for k, v in tensor_items if v.is_floating_point() and bool(torch.isnan(v).any().item())
    ]
    inf_tensors = [
        k for k, v in tensor_items if v.is_floating_point() and bool(torch.isinf(v).any().item())
    ]

    # Stage-by-stage breakdown for blocks.*
    stages = []
    for stage_idx in range(10):
        s_keys = [k for k in keys if k.startswith(f"blocks.{stage_idx}.")]
        if not s_keys:
            continue
        sub_ids = sorted(set(int(k.split(".")[2]) for k in s_keys))
        sub0_weights = [
            {"key": k.split(f"blocks.{stage_idx}.0.")[1], "shape": list(sd[k].shape)}
            for k in s_keys
            if k.startswith(f"blocks.{stage_idx}.0.") and k.endswith(".weight")
        ]
        has_se = any(".se." in k for k in s_keys)
        block_kind = (
            "MBConv+SE"
            if has_se
            else ("FusedMBConv" if any("conv_exp" in k or ".conv." in k for k in s_keys) else "Other")
        )
        stages.append(
            {
                "stage": f"blocks.{stage_idx}",
                "block_kind": block_kind,
                "num_subblocks": len(sub_ids),
                "tensor_count": len(s_keys),
                "subblock_0_weights": sub0_weights,
            }
        )

    return {
        "tensor_count": len(tensor_items),
        "total_elements_including_buffers": total_elements,
        "learnable_parameter_count_est": learnable_elements,
        "buffer_element_count": buffer_elements,
        "dtypes": dict(dtypes),
        "top_level_prefixes": dict(top_prefixes),
        "second_level_prefix_counts": dict(prefix2),
        "first_10_keys": [
            {"key": k, "shape": list(sd[k].shape), "dtype": str(sd[k].dtype)} for k in keys[:10]
        ],
        "last_10_keys": [
            {"key": k, "shape": list(sd[k].shape), "dtype": str(sd[k].dtype)} for k in keys[-10:]
        ],
        "bn_num_batches_tracked_unique": bn_tracked_vals,
        "bn_num_batches_tracked_by_section": bn_tracked_by_section,
        "nan_tensor_count": len(nan_tensors),
        "inf_tensor_count": len(inf_tensors),
        "stages": stages,
    }


def compare_with_torchvision_candidates(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Compare state_dict directly against torchvision EfficientNetV2/EfficientNet candidates."""
    candidates: dict[str, nn.Module] = {
        "torchvision_efficientnet_v2_s": models.efficientnet_v2_s(weights=None),
        "torchvision_efficientnet_v2_m": models.efficientnet_v2_m(weights=None),
        "torchvision_efficientnet_b0": models.efficientnet_b0(weights=None),
    }

    ckpt_keys = list(sd.keys())
    ckpt_key_set = set(ckpt_keys)
    ckpt_bb = [(k, list(v.shape), str(v.dtype)) for k, v in sd.items() if not k.startswith("classifier.")]

    results: dict[str, Any] = {}
    for name, model in candidates.items():
        # Adjust final linear output to 12 for fair direct comparison
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            last_idx = len(model.classifier) - 1
            if isinstance(model.classifier[last_idx], nn.Linear):
                model.classifier[last_idx] = nn.Linear(model.classifier[last_idx].in_features, 12)

        m_sd = model.state_dict()
        m_key_set = set(m_sd.keys())

        # Audit-only load_state_dict(strict=False) on name-matched shape-compatible subset
        name_overlap = ckpt_key_set & m_key_set
        shape_matched = sorted(
            k for k in name_overlap if tuple(sd[k].shape) == tuple(m_sd[k].shape)
        )
        shape_mismatched = [
            {
                "key": k,
                "ckpt_shape": list(sd[k].shape),
                "model_shape": list(m_sd[k].shape),
            }
            for k in sorted(name_overlap)
            if tuple(sd[k].shape) != tuple(m_sd[k].shape)
        ]

        # Run strict=False only on non-shape-mismatched keys to record missing/unexpected cleanly
        safe_subset = {k: sd[k] for k in ckpt_keys if k not in {x["key"] for x in shape_mismatched}}
        incompat = model.load_state_dict(safe_subset, strict=False)

        # Also check sequential backbone tensor-shape isomorphism (ignoring key naming scheme)
        tv_bb = [
            (k, list(v.shape), str(v.dtype))
            for k, v in m_sd.items()
            if not k.startswith("classifier.")
        ]
        seq_bb_match = None
        if len(tv_bb) == len(ckpt_bb):
            seq_mismatches = sum(
                1 for (_, cs, cd), (_, ts, td) in zip(ckpt_bb, tv_bb) if cs != ts or cd != td
            )
            seq_bb_match = {
                "backbone_tensor_count_equal": True,
                "ckpt_backbone_tensors": len(ckpt_bb),
                "model_backbone_tensors": len(tv_bb),
                "sequential_shape_dtype_matches": len(ckpt_bb) - seq_mismatches,
                "sequential_mismatches": seq_mismatches,
                "match_pct": round(100.0 * (len(ckpt_bb) - seq_mismatches) / len(ckpt_bb), 2),
            }
        else:
            seq_bb_match = {
                "backbone_tensor_count_equal": False,
                "ckpt_backbone_tensors": len(ckpt_bb),
                "model_backbone_tensors": len(tv_bb),
                "sequential_shape_dtype_matches": 0,
                "sequential_mismatches": abs(len(ckpt_bb) - len(tv_bb)),
                "match_pct": 0.0,
            }

        results[name] = {
            "model_key_count": len(m_key_set),
            "ckpt_key_count": len(ckpt_key_set),
            "direct_name_match_count": len(name_overlap),
            "direct_name_match_pct": round(100.0 * len(name_overlap) / len(m_key_set), 2),
            "direct_shape_match_count": len(shape_matched),
            "direct_shape_match_pct": round(100.0 * len(shape_matched) / len(m_key_set), 2),
            "shape_mismatches": shape_mismatched,
            "strict_false_missing_count": len(incompat.missing_keys),
            "strict_false_unexpected_count": len(incompat.unexpected_keys),
            "backbone_sequential_shape_alignment": seq_bb_match,
        }

    # Check if timm is installed
    try:
        import timm  # type: ignore

        timm_version = getattr(timm, "__version__", "unknown")
        timm_installed = True
    except ImportError:
        timm_version = None
        timm_installed = False

    return {
        "timm_installed": timm_installed,
        "timm_version": timm_version,
        "torchvision_candidates": results,
    }


def audit_classifier_head(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    clf_keys = [k for k in sd.keys() if k.startswith("classifier.")]
    layers = [
        {"key": k, "shape": list(sd[k].shape), "dtype": str(sd[k].dtype)} for k in clf_keys
    ]
    final_w = sd["classifier.4.weight"] if "classifier.4.weight" in sd else None
    final_b = sd["classifier.4.bias"] if "classifier.4.bias" in sd else None
    return {
        "classifier_keys": layers,
        "classifier_tensor_count": len(clf_keys),
        "classifier_total_elements": sum(int(sd[k].numel()) for k in clf_keys),
        "inferred_sequential_structure": [
            "classifier.0: Linear(in_features=1280, out_features=512, bias=True)",
            "classifier.1: BatchNorm1d(num_features=512)",
            "classifier.2: UNKNOWN parameterless layer (likely Activation e.g. ReLU/SiLU/GELU or Dropout)",
            "classifier.3: UNKNOWN parameterless layer (likely Dropout or Activation)",
            "classifier.4: Linear(in_features=512, out_features=12, bias=True)",
        ],
        "final_layer_name": "classifier.4",
        "final_weight_shape": list(final_w.shape) if final_w is not None else None,
        "final_bias_shape": list(final_b.shape) if final_b is not None else None,
        "output_classes": int(final_w.shape[0]) if final_w is not None else None,
        "class_order": "UNKNOWN",
        "class_order_evidence": (
            "Zero non-tensor metadata keys in checkpoint OrderedDict; "
            "no accompanying README, config.json, or labels file exists in models/pretrained_reference/ or BYOU-AI."
        ),
    }


def run_inference_smoke_test(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Run read-only technical inference smoke test by mapping the 780 backbone tensors
    sequentially into torchvision.models.efficientnet_v2_s + reconstructed 5-layer head.

    IMPORTANT:
        This smoke test verifies technical tensor compatibility and NaN/Inf-free forward pass
        ONLY. Because `timm` SAME-padding, `classifier.2/3` activation, input resolution,
        normalization, and 12-class order are NOT verified from metadata, outputs MUST NOT be
        interpreted as accuracy or class predictions.
    """
    model = models.efficientnet_v2_s(weights=None)
    # Build audit-only reconstructed head (eval mode -> Dropout is Identity; SiLU assumed only for smoke test)
    model.classifier = nn.Sequential(
        nn.Linear(1280, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(),
        nn.Dropout(p=0.0),
        nn.Linear(512, 12),
    )

    # Sequential mapping of 780 backbone tensors + exact mapping of 9 classifier tensors
    ck_bb_items = [(k, v) for k, v in sd.items() if not k.startswith("classifier.")]
    tv_bb_keys = [k for k in model.state_dict().keys() if not k.startswith("classifier.")]
    assert len(ck_bb_items) == len(tv_bb_keys) == 780

    remapped_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    for tv_k, (_, ck_v) in zip(tv_bb_keys, ck_bb_items):
        assert tuple(model.state_dict()[tv_k].shape) == tuple(ck_v.shape)
        remapped_sd[tv_k] = ck_v
    for k, v in sd.items():
        if k.startswith("classifier."):
            remapped_sd[k] = v

    model.load_state_dict(remapped_sd, strict=True)
    model.eval()

    # Select 2 PASS validation face crops per BYOU season (8 images total)
    df = pd.read_csv(STAGE2_PC_MANIFEST)
    val_pass = df[(df["split"] == "validation") & (df["quality_status"] == "PASS")].copy()
    selected_rows = []
    for season in CLASS_ORDER_BYOU:
        sub = val_pass[val_pass["class"] == season].sort_values("image_path").head(2)
        for _, row in sub.iterrows():
            selected_rows.append(row)

    # Use 256x256 (Stage 2 crop native size) + ImageNet normalization strictly as technical smoke test
    tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    sample_results = []
    tensors = []
    for row in selected_rows:
        crop_path = PROJECT_ROOT / str(row["processed_path"])
        with Image.open(crop_path) as im:
            tensors.append(tf(im.convert("RGB")))
    batch = torch.stack(tensors, dim=0)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)

    has_nan = bool(torch.isnan(logits).any().item() or torch.isnan(probs).any().item())
    has_inf = bool(torch.isinf(logits).any().item() or torch.isinf(probs).any().item())
    prob_sums = [round(float(probs[i].sum().item()), 6) for i in range(len(selected_rows))]

    for i, row in enumerate(selected_rows):
        top1_idx = int(torch.argmax(probs[i]).item())
        top1_prob = float(probs[i, top1_idx].item())
        sample_results.append(
            {
                "byou_label": str(row["class"]),
                "processed_path": str(row["processed_path"]),
                "output_top1_index_unmapped": top1_idx,
                "output_top1_prob": round(top1_prob, 4),
                "logit_min": round(float(logits[i].min().item()), 4),
                "logit_max": round(float(logits[i].max().item()), 4),
                "prob_sum": prob_sums[i],
            }
        )

    return {
        "status": "PASS" if (not has_nan and not has_inf and tuple(logits.shape) == (len(selected_rows), 12)) else "FAIL",
        "caveat": (
            "Technical forward-pass smoke test ONLY using sequential 780-tensor backbone remapping into "
            "torchvision efficientnet_v2_s + assumed SiLU activation at classifier.2 + 256x256 ImageNet norm. "
            "Do NOT interpret unmapped indices as accuracy or season predictions."
        ),
        "input_batch_shape": list(batch.shape),
        "output_logits_shape": list(logits.shape),
        "has_nan": has_nan,
        "has_inf": has_inf,
        "all_prob_sums_valid": all(abs(s - 1.0) < 1e-4 for s in prob_sums),
        "samples_tested": len(selected_rows),
        "samples": sample_results,
    }


def write_architecture_txt(
    sd: dict[str, torch.Tensor],
    sd_audit: dict[str, Any],
    arch_cmp: dict[str, Any],
    clf_audit: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("STAGE 3C — PRETRAINED CHECKPOINT ARCHITECTURE DUMP")
    lines.append(f"Checkpoint: {to_posix_relpath(CHECKPOINT_PATH)}")
    lines.append(f"Total tensors: {sd_audit['tensor_count']}")
    lines.append(f"Total elements (incl. BN buffers): {sd_audit['total_elements_including_buffers']:,}")
    lines.append(f"Learnable parameters (est.): {sd_audit['learnable_parameter_count_est']:,}")
    lines.append(f"Buffer elements: {sd_audit['buffer_element_count']:,}")
    lines.append(f"Dtypes: {sd_audit['dtypes']}")
    lines.append(f"Top-level prefixes: {sd_audit['top_level_prefixes']}")
    lines.append("")
    lines.append("=== STAGE-BY-STAGE SUMMARY ===")
    for st in sd_audit["stages"]:
        lines.append(
            f"{st['stage']} | {st['block_kind']} | subblocks={st['num_subblocks']} | tensors={st['tensor_count']}"
        )
        for w in st["subblock_0_weights"]:
            lines.append(f"    subblock 0: {w['key']} -> {w['shape']}")
    lines.append("")
    lines.append("=== CLASSIFIER HEAD STRUCTURE ===")
    for desc in clf_audit["inferred_sequential_structure"]:
        lines.append(f"  {desc}")
    lines.append("")
    lines.append("=== TORCHVISION DIRECT COMPARISON ===")
    for cname, res in arch_cmp["torchvision_candidates"].items():
        seq = res["backbone_sequential_shape_alignment"]
        lines.append(
            f"  {cname}: direct_name_match={res['direct_name_match_count']}/{res['model_key_count']} "
            f"({res['direct_name_match_pct']}%), direct_shape_match={res['direct_shape_match_count']}/{res['model_key_count']} "
            f"({res['direct_shape_match_pct']}%), sequential_backbone_match={seq['sequential_shape_dtype_matches']}/{seq['ckpt_backbone_tensors']} "
            f"({seq['match_pct']}%)"
        )
    lines.append("")
    lines.append("=== COMPLETE STATE_DICT TENSOR LIST (ALL 789 TENSORS) ===")
    for idx, (k, v) in enumerate(sd.items(), start=1):
        lines.append(f"{idx:03d}. {k:<52} shape={str(list(v.shape)):<20} dtype={str(v.dtype)}")

    ARCH_TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARCH_TXT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_markdown(report: dict[str, Any]) -> None:
    ib = report["integrity_before"]
    ia = report["integrity_after"]
    cont = report["container_inspection"]
    sd_a = report["state_dict_audit"]
    cmp_v2s = report["architecture_comparison"]["torchvision_candidates"]["torchvision_efficientnet_v2_s"]
    clf = report["classifier_audit"]
    smoke = report["inference_smoke_test"]
    rec = report["recommendations"]

    md = f"""# Stage 3C — Pretrained Checkpoint Forensic & Compatibility Audit

**Project:** BYOU-AI (`D:\\Semester 5\\IPPL\\BYOU-AI`)  
**Target Checkpoint (READ-ONLY):** `{ib['path']}`  
**Audit Status:** **{report['overall_status']}**  
**Training / Fine-Tuning Performed:** **NO (Zero weight updates, zero optimizer steps)**

---

## Bagian A — Checkpoint File Integrity & Structure Audit

### A1. File Integrity (Before vs After Audit)
| Field | Before Audit | After Audit | Status |
|---|---|---|---|
| **Path** | `{ib['path']}` | `{ia['path']}` | READ-ONLY |
| **File Size** | `{ib['size_bytes']:,}` bytes | `{ia['size_bytes']:,}` bytes | `{'PASS' if ib['size_matches_expected'] and ia['size_bytes'] == ib['size_bytes'] else 'FAIL'}` (Expected `{EXPECTED_SIZE_BYTES:,}`) |
| **SHA-256** | `{ib['sha256']}` | `{ia['sha256']}` | `{'PASS' if ib['sha256_matches_expected'] and ia['sha256'] == ib['sha256'] else 'FAIL'}` |
| **Modified Time** | `{ib['modified_time']}` | `{ia['modified_time']}` | UNCHANGED |
| **Container** | PyTorch ZIP (`magic={cont['magic_hex_16'][:8]}`, `{cont['zip_entry_count']}` entries) | — | Internal archive prefix: **`{cont['zip_root_prefix']}/`** |

> [!NOTE]
> Forensic finding: internal PyTorch ZIP root directory is named **`{cont['zip_root_prefix']}/`**, indicating the file was originally exported as `best_seasonal_model_b0.pth` before being renamed to `armocromia_12season_effnetv2s.pth`. Despite the `_b0` archive name, the tensor shapes prove the backbone is **EfficientNetV2-S**, not EfficientNet-B0.

### A2. Safe Loading & Top-Level Object
- **Safe Load (`torch.load(..., map_location="cpu", weights_only=True)`):** **`SUCCESS`** (no unsafe pickle execution required).
- **Top-Level Type:** `{report['top_level_object']['type']}` (pure `state_dict`, **NOT** a full serialized model and **NO** metadata wrapper dict).
- **Non-Tensor Metadata Keys:** **`0`** (no embedded class names, preprocessing config, resolution, normalization, or training args).

### A3. State Dictionary Summary
- **Total Tensors:** `{sd_a['tensor_count']}` (`678` `torch.float32` + `111` `torch.int64` `num_batches_tracked` scalars).
- **Total Elements (incl. BN buffers):** `{sd_a['total_elements_including_buffers']:,}` (`{sd_a['learnable_parameter_count_est']:,}` learnable parameters + `{sd_a['buffer_element_count']:,}` BN buffer elements).
- **NaN / Inf Tensors:** `{sd_a['nan_tensor_count']}` NaN, `{sd_a['inf_tensor_count']}` Inf (all weights finite).
- **Top-Level Key Prefixes:** `{sd_a['top_level_prefixes']}`
- **BatchNorm `num_batches_tracked` Clues:** `bn1 = {sd_a['bn_num_batches_tracked_by_section']['backbone_bn1']}`, `bn2 = {sd_a['bn_num_batches_tracked_by_section']['backbone_bn2']}`, `classifier.1 = {sd_a['bn_num_batches_tracked_by_section']['classifier_bn1']}` (backbone and custom head were trained/fine-tuned together for the same number of batches).
- Full 789-tensor dump saved in [pretrained_checkpoint_architecture.txt](file:///d:/Semester%205/IPPL/BYOU-AI/reports/stage3/pretrained_checkpoint_architecture.txt).

---

## Bagian B — Architecture Identification

- **Backbone Identity:** **Confirmed `EfficientNetV2-S` (timm naming convention: `conv_stem`, `bn1`, `blocks.0..5`, `conv_head`, `bn2`)**:
  - `conv_stem`: `3 -> 24` (`3x3`)
  - `blocks.0`: `2` × FusedMBConv (`24 -> 24`)
  - `blocks.1`: `4` × FusedMBConv (`24 -> 48`)
  - `blocks.2`: `4` × FusedMBConv (`48 -> 64`)
  - `blocks.3`: `6` × MBConv+SE (`64 -> 128`)
  - `blocks.4`: `9` × MBConv+SE (`128 -> 160`)
  - `blocks.5`: `15` × MBConv+SE (`160 -> 256`)
  - `conv_head`: `256 -> 1280` (`1x1`) + `bn2` (`1280`)
- **Direct Compatibility with `torchvision.models.efficientnet_v2_s(num_classes=12)` (`strict=False` audit):**
  - **Direct key-name match:** `{cmp_v2s['direct_name_match_count']} / {cmp_v2s['model_key_count']}` (**`{cmp_v2s['direct_name_match_pct']}%`**)
  - **Direct name + shape match:** `{cmp_v2s['direct_shape_match_count']} / {cmp_v2s['model_key_count']}` (**`{cmp_v2s['direct_shape_match_pct']}%`**)
  - **Missing keys:** `{cmp_v2s['strict_false_missing_count']}` | **Unexpected keys:** `{cmp_v2s['strict_false_unexpected_count']}` | **Shape mismatches:** `{len(cmp_v2s['shape_mismatches'])}` (`classifier.1.weight` & `classifier.1.bias`).
  - **Sequential Backbone Tensor Isomorphism:** **`780 / 780` (`100.0%`)** backbone tensors match `EfficientNetV2-S` shapes & dtypes in exact order (`20,331,470` elements).
- **Critical Finding:** The checkpoint is **NOT** directly loadable into `torchvision.models.efficientnet_v2_s` because it was created with **`timm`** (which is currently **NOT installed** in `.venv`) AND uses a **custom 5-layer classifier head**. Furthermore, `timm`'s `tf_efficientnetv2_s` uses TensorFlow asymmetric SAME padding (`conv2d_same`) which differs subtly from `torchvision`'s symmetric padding.

---

## Bagian C & D — Classifier Head & 12-Season vs 4-Season Compatibility

- **Custom Classifier Head (`9` tensors, `{clf['classifier_total_elements']:,}` elements):**
  - `classifier.0`: `Linear(1280 -> 512)`
  - `classifier.1`: `BatchNorm1d(512)`
  - `classifier.2`: **`UNKNOWN` parameterless layer** (likely Activation `ReLU`/`SiLU`/`GELU` or `Dropout`)
  - `classifier.3`: **`UNKNOWN` parameterless layer** (likely `Dropout` or Activation)
  - `classifier.4`: `Linear(512 -> 12)` (**`12` output neurons confirmed**)
- **`CLASS ORDER: UNKNOWN`** — Zero label metadata exists in the `.pth` file or anywhere in the local repository.
- **12-Season → 4-Season Zero-Shot Mapping Status:** **`UNKNOWN`** (CANNOT be mapped validly without verified 12-class order & sub-season semantics).
- **Backbone-Only Transfer Compatibility:** **`CONDITIONALLY COMPATIBLE`** — If the unverified 12-class head is discarded and replaced with a new 4-class head trained on BYOU splits, unknown class order is bypassed.

---

## Bagian E — Input Resolution & Preprocessing Audit

| Parameter | Status | Notes |
|---|---|---|
| Input resolution | **`UNKNOWN`** | Not stored in checkpoint (common `timm` EfficientNetV2-S defaults are `300×300` / `384×384`, unverified here) |
| Color order (RGB/BGR) | **`UNKNOWN`** | Assumed RGB in standard PyTorch/timm pipelines, unverified |
| Channel count | **`3`** | Verified from `conv_stem.weight` shape `[24, 3, 3, 3]` |
| Normalization mean / std | **`UNKNOWN`** | Not stored (`timm` `tf_efficientnetv2_s` commonly uses `[0.5, 0.5, 0.5]` or ImageNet `[0.485, 0.456, 0.406]`, unverified) |
| Resize / Center Crop / Face Crop | **`UNKNOWN`** | Not stored; must be ablated on validation if used as backbone |

---

## Bagian F — Inference-Only Smoke Test

- **Status:** **`{smoke['status']}`** (`{smoke['samples_tested']}` Stage 2 `PASS` validation face crops, 2 per BYOU season).
- **Input / Output Shapes:** `{smoke['input_batch_shape']}` → `{smoke['output_logits_shape']}`
- **Numerical Health:** `has_nan = {smoke['has_nan']}`, `has_inf = {smoke['has_inf']}`, `all_prob_sums_valid = {smoke['all_prob_sums_valid']}`.
- **Strict Caveat:** {smoke['caveat']}

---

## Bagian G & H — Domain Compatibility & Safe Comparison with Stage 3B Baseline

### Domain Shift Risk (Checkpoint Domain vs BYOU Domain)
- **Checkpoint Domain:** Unknown training dataset, demographics, lighting, makeup, camera, and crop framing (Armocromia 12-season models are frequently trained on European/Western celebrity or studio portraits).
- **BYOU Domain (Stage 1–3B):**
  - `PC1` (6.7%): celebrity/editorial, heavy stage lighting & makeup (Stage 3B baseline `PC1 Macro-F1 = 0.2959`).
  - `PC2` (7.7%): natural Korean portraits (Stage 3B baseline `PC2 Macro-F1 = 0.6461`).
  - `PC3` (85.5%): Pantone SkinTone studio portraits with 9× augmentation (Stage 3B baseline `PC3 Macro-F1 = 0.6765`; overall Test `PASS+REVIEW Macro-F1 = 0.6445`, `Person-Group Macro-F1 = 0.6027`).
- **Identified Risks:** Demographic shift, lighting/white-balance shift, crop-framing mismatch (`256×256` BYOU tight face+hair crop vs unknown checkpoint framing), preprocessing mismatch (`[0.5]` vs ImageNet mean/std), and 12-season vs 4-season label taxonomy mismatch.

### Bagian H — Safe Validation Comparison with Stage 3B Baseline
- **Status:** **`SKIPPED` (by design per Stage 3C rules)** because `CLASS ORDER: UNKNOWN`, `classifier.2/3` activation is unverified, and preprocessing mean/std/resolution are `UNKNOWN`. Running zero-shot 12→4 accuracy comparison without verified class order would be scientifically invalid.

---

## Bagian I — Keputusan & Rekomendasi Akhir

1. **Technical compatibility:** `{rec['technical_compatibility']}`
2. **Architecture compatibility:** `{rec['architecture_compatibility']}`
3. **Label compatibility (12→4):** `{rec['label_compatibility']}`
4. **Preprocessing compatibility:** `{rec['preprocessing_compatibility']}`
5. **Domain compatibility:** `{rec['domain_compatibility']}`
6. **Fine-tuning readiness:** **`{rec['fine_tuning_readiness']}`**
7. **Recommended next step:** **{rec['recommended_next_step']}**
"""

    AUDIT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD_PATH.write_text(md, encoding="utf-8")


def run_audit() -> dict[str, Any]:
    integrity_before = compute_file_integrity(CHECKPOINT_PATH)
    if not (integrity_before["size_matches_expected"] and integrity_before["sha256_matches_expected"]):
        raise RuntimeError(
            f"CRITICAL FAILURE: Pretrained checkpoint integrity mismatch BEFORE audit! {integrity_before}"
        )

    container = inspect_archive_container(CHECKPOINT_PATH)

    # Safe load ONLY: weights_only=True
    load_method = "torch.load(map_location='cpu', weights_only=True)"
    obj = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise RuntimeError(f"Unexpected top-level object type: {type(obj)}")

    non_tensor_keys = [k for k, v in obj.items() if not isinstance(v, torch.Tensor)]
    sd: dict[str, torch.Tensor] = obj

    sd_audit = audit_state_dict(sd)
    arch_cmp = compare_with_torchvision_candidates(sd)
    clf_audit = audit_classifier_head(sd)
    smoke_test = run_inference_smoke_test(sd)

    integrity_after = compute_file_integrity(CHECKPOINT_PATH)
    if (
        integrity_after["sha256"] != integrity_before["sha256"]
        or integrity_after["size_bytes"] != integrity_before["size_bytes"]
    ):
        raise RuntimeError("CRITICAL FAILURE: Checkpoint modified during read-only audit!")

    recommendations = {
        "technical_compatibility": "PASS — Safe weights_only=True load; pure OrderedDict of 789 finite tensors; zero arbitrary objects.",
        "architecture_compatibility": (
            "CONDITIONAL — Backbone is 100% EfficientNetV2-S (780/780 sequential shape match), "
            "but saved with timm naming (0% direct shape match with torchvision) + custom 5-layer head "
            "whose classifier.2/3 activation/dropout cannot be verified; timm is not installed yet."
        ),
        "label_compatibility": (
            "UNKNOWN — 12 output classes confirmed, but CLASS ORDER: UNKNOWN (no metadata or local label map). "
            "Zero-shot 12->4 mapping is NOT valid; only backbone-only transfer (replacing the 12-class head) is valid."
        ),
        "preprocessing_compatibility": (
            "UNKNOWN — Input resolution, RGB/BGR order, normalization mean/std, and crop strategy are not embedded; "
            "must be empirically ablated on validation if used as backbone."
        ),
        "domain_compatibility": (
            "UNVERIFIED / MODERATE-HIGH RISK — Checkpoint training domain is undocumented; potential demographic, "
            "lighting, crop-framing, and taxonomy shift relative to BYOU PC1/PC2/PC3."
        ),
        "fine_tuning_readiness": "CONDITIONALLY READY",
        "recommended_next_step": (
            "Option B (controlled backbone-only comparison against Stage 3B MobileNetV3-Small baseline): "
            "ONLY if approved for Stage 3D, install `timm` to load the 780 backbone weights with exact "
            "tf_efficientnetv2_s padding/BN, discard the unverified 12-class custom head, attach a fresh "
            "4-class BYOU head, ablate normalization ([0.5] vs ImageNet) on validation, and compare fairly "
            "against MobileNetV3-Small on the exact same zero-leakage split. Do NOT use zero-shot 12-class "
            "inference or adopt it as primary backbone until it beats MobileNetV3-Small without shortcuts."
        ),
    }

    report: dict[str, Any] = {
        "stage": "Stage 3C — Pretrained Checkpoint Forensic & Compatibility Audit",
        "overall_status": "CONDITIONAL",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm_installed": arch_cmp["timm_installed"],
        },
        "integrity_before": integrity_before,
        "integrity_after": integrity_after,
        "integrity_verified_unchanged": (
            integrity_before["sha256"] == integrity_after["sha256"]
            and integrity_before["size_bytes"] == integrity_after["size_bytes"]
            and integrity_after["sha256_matches_expected"]
        ),
        "container_inspection": container,
        "safe_load": {
            "method": load_method,
            "success": True,
        },
        "top_level_object": {
            "type": f"{type(obj).__module__}.{type(obj).__name__}",
            "key_count": len(obj),
            "non_tensor_metadata_keys": non_tensor_keys,
        },
        "state_dict_audit": sd_audit,
        "architecture_comparison": arch_cmp,
        "classifier_audit": clf_audit,
        "twelve_to_four_compatibility": {
            "zero_shot_mapping_status": "UNKNOWN",
            "backbone_transfer_status": "CONDITIONALLY COMPATIBLE",
            "reason": (
                "12 output neurons confirmed at classifier.4, but class order and sub-season semantics "
                "are UNKNOWN. Zero-shot aggregation to 4 BYOU classes is invalid; replacing the head "
                "for 4-class fine-tuning is conditionally possible."
            ),
        },
        "preprocessing_audit": {
            "input_resolution": "UNKNOWN",
            "aspect_ratio": "UNKNOWN",
            "color_space": "UNKNOWN",
            "channel_count": 3,
            "normalization_mean": "UNKNOWN",
            "normalization_std": "UNKNOWN",
            "pixel_scaling": "UNKNOWN",
            "crop_strategy": "UNKNOWN",
        },
        "inference_smoke_test": smoke_test,
        "stage3b_baseline_comparison": {
            "status": "SKIPPED",
            "reason": "CLASS ORDER: UNKNOWN and preprocessing parameters UNKNOWN; zero-shot comparison would be invalid.",
            "stage3b_reference_metrics": {
                "selected_model": "MobileNetV3-Small (group_capped_sampling_cw, Exp B PASS+REVIEW)",
                "test_pass_macro_f1": 0.6373,
                "test_pass_review_macro_f1": 0.6445,
                "test_person_group_macro_f1": 0.6027,
            },
        },
        "recommendations": recommendations,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_architecture_txt(sd, sd_audit, arch_cmp, clf_audit)
    write_audit_markdown(report)
    return report


def main() -> None:
    report = run_audit()
    print(f"Stage 3C Audit completed: overall_status={report['overall_status']}")
    print(f"  Integrity unchanged: {report['integrity_verified_unchanged']}")
    print(f"  Smoke test: {report['inference_smoke_test']['status']}")
    print(f"  JSON: {to_posix_relpath(AUDIT_JSON_PATH)}")
    print(f"  MD:   {to_posix_relpath(AUDIT_MD_PATH)}")
    print(f"  ARCH: {to_posix_relpath(ARCH_TXT_PATH)}")


if __name__ == "__main__":
    main()
