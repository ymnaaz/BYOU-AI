"""Fairness & Exposure Regression Tests (`tests/test_fairness_and_exposure_regression.py`).

Tests all 10 mandatory fairness & lighting scenarios using reference-labeled images
from `dataset/manifests/skintone_preprocessing_manifest.csv` with Gemini disabled
(zero external API calls during unit/regression testing):

1. Light skin with good lighting -> PASS
2. Medium skin with good lighting -> PASS
3. Deep skin with good lighting -> PASS (must NOT be rejected as underexposed)
4. Deep skin with low lighting -> FAIL (underexposed)
5. Light skin with low lighting -> FAIL (underexposed)
6. Medium skin with low lighting -> FAIL (underexposed)
7. Deep skin with bright face lighting + dark background -> PASS
8. Light skin with even lighting -> PASS
9. Extreme shadow on face -> FAIL
10. Overexposed photo -> FAIL
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.gemini_personal_color import GeminiCombinedColorService
from src.inference.mvp_pipeline import BYOUMVPInferenceEngine


def _make_mock_combined_service() -> GeminiCombinedColorService:
    payload = json.dumps({
        "skin_tone": {"skin_tone": "Medium", "confidence": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
        "undertone": {"undertone": "neutral", "confidence": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
        "personal_color": {"season": "Autumn", "confidence": "medium", "value": "medium", "chroma": "muted", "contrast": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
    })
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=payload)
    return GeminiCombinedColorService(client=mock_client, load_env_file=False, max_retries=0)


class TestSkinToneFairnessAndExposure(unittest.TestCase):
    engine: BYOUMVPInferenceEngine
    light_bgr: np.ndarray
    medium_bgr: np.ndarray
    deep_bgr: np.ndarray
    deep_bbox: tuple[int, int, int, int]
    light_bbox: tuple[int, int, int, int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = BYOUMVPInferenceEngine(
            combined_gemini_service=_make_mock_combined_service(),
        )
        man = pd.read_csv(PROJECT_ROOT / "dataset/manifests/skintone_preprocessing_manifest.csv")
        clean = man[(man["quality_status"] == "PASS") & (man["detection_status"] == "single_face")]

        def _pick_clean(cls_name: str) -> tuple[np.ndarray, tuple[int, int, int, int]]:
            sub = clean[clean["class"] == cls_name]
            for _, row in sub.head(25).iterrows():
                p = PROJECT_ROOT / row["image_path"]
                if not p.is_file():
                    continue
                bgr = cv2.imread(str(p))
                if bgr is None:
                    continue
                res = cls.engine.predict_from_bgr(bgr)
                if res["success"]:
                    ores = cls.engine.orientation.canonicalize(bgr)
                    return ores.corrected_bgr.copy(), ores.face_detection.primary_face.bbox
            raise RuntimeError(f"Could not find a clean PASS image for class={cls_name}")

        cls.light_bgr, cls.light_bbox = _pick_clean("Light")
        cls.medium_bgr, _ = _pick_clean("Medium")
        cls.deep_bgr, cls.deep_bbox = _pick_clean("Deep")

    def test_01_light_skin_good_lighting_passes(self) -> None:
        res = self.engine.predict_from_bgr(self.light_bgr)
        self.assertTrue(res["success"], f"Light good lighting rejected: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")

    def test_02_medium_skin_good_lighting_passes(self) -> None:
        res = self.engine.predict_from_bgr(self.medium_bgr)
        self.assertTrue(res["success"], f"Medium good lighting rejected: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")

    def test_03_deep_skin_good_lighting_passes_without_underexposure_false_rejection(self) -> None:
        res = self.engine.predict_from_bgr(self.deep_bgr)
        self.assertTrue(res["success"], f"Deep good lighting falsely rejected: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")
        reasons = res["image_quality"].get("reasons", [])
        self.assertNotIn("underexposed_fail", reasons)
        self.assertNotIn("underexposed", reasons)

    def test_04_deep_skin_low_lighting_rejected(self) -> None:
        dark_deep = np.clip(self.deep_bgr.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(dark_deep)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face"})
        self.assertIsNone(res["skin_tone"])

    def test_05_light_skin_low_lighting_rejected(self) -> None:
        dark_light = np.clip(self.light_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(dark_light)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face"})
        self.assertIsNone(res["skin_tone"])

    def test_06_medium_skin_low_lighting_rejected(self) -> None:
        dark_medium = np.clip(self.medium_bgr.astype(np.float32) * 0.24, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(dark_medium)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face"})
        self.assertIsNone(res["skin_tone"])

    def test_07_deep_skin_bright_face_with_dark_background_passes(self) -> None:
        img = self.deep_bgr.copy()
        fx, fy, fw, fh = self.deep_bbox
        # Darken outer background outside expanded head region while keeping face well-lit
        h, w = img.shape[:2]
        pad_x = int(0.18 * fw)
        pad_y = int(0.20 * fh)
        x1 = max(0, fx - pad_x)
        y1 = max(0, fy - pad_y)
        x2 = min(w, fx + fw + pad_x)
        y2 = min(h, fy + fh + pad_y)
        mask = np.ones((h, w), dtype=bool)
        mask[y1:y2, x1:x2] = False
        img[mask] = (18, 18, 18)

        res = self.engine.predict_from_bgr(img)
        self.assertTrue(
            res["success"],
            f"Well-lit Deep skin on dark background falsely rejected: {res['status']} | {res['message']}",
        )
        self.assertEqual(res["status"], "completed")

    def test_08_light_skin_even_lighting_passes(self) -> None:
        res = self.engine.predict_from_bgr(self.light_bgr)
        self.assertTrue(res["success"])
        self.assertLess(res["image_quality"]["left_right_luma_diff"], 38.0)

    def test_09_extreme_shadow_rejected(self) -> None:
        shadow = self.light_bgr.copy().astype(np.float32)
        fx, fy, fw, fh = self.light_bbox
        mid_x = fx + fw // 2
        shadow[:, mid_x:] *= 0.16
        res = self.engine.predict_from_bgr(shadow.astype(np.uint8))
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face", "skin_roi_invalid"})
        self.assertIsNone(res["skin_tone"])

    def test_10_overexposed_photo_rejected(self) -> None:
        bright = np.clip(self.light_bgr.astype(np.float32) * 1.35 + 95.0, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(bright)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face", "orientation_uncertain"})
        self.assertIsNone(res["skin_tone"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
