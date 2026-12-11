"""Unit & Integration Tests for `POST /api/v1/test/skintone-compare`."""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import app as fastapi_app
from src.inference.gemini_personal_color import GeminiPersonalColorService
from src.inference.gemini_undertone import GeminiUndertoneService
from src.inference.mvp_pipeline import (
    BYOUMVPInferenceEngine,
    SKINTONE_STAGE3A_FALLBACK_PATH,
)

api_module = importlib.import_module("src.api.app")


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to encode test JPEG")
    return buf.tobytes()


class TestSkinToneCompareEndpoint(unittest.TestCase):
    valid_jpeg: bytes
    dark_jpeg: bytes

    @classmethod
    def setUpClass(cls) -> None:
        df = pd.read_csv(PROJECT_ROOT / "dataset/manifests/skintone_preprocessing_manifest.csv")
        row = df[(df["class"] == "Medium") & (df["quality_status"] == "PASS") & (df["detection_status"] == "single_face")].iloc[0]
        bgr = cv2.imread(str(PROJECT_ROOT / row["image_path"]))
        if bgr is None:
            raise RuntimeError("Could not load test image")
        cls.valid_jpeg = _encode_jpeg(bgr)
        cls.dark_jpeg = _encode_jpeg(np.clip(bgr.astype(np.float32) * 0.20, 0, 255).astype(np.uint8))

    def test_01_compare_valid_photo_returns_both_models_probabilities_and_latency(self) -> None:
        with TestClient(fastapi_app) as client:
            orig_svc = api_module._engine.undertone_service
            api_module._engine.undertone_service = GeminiUndertoneService(api_key="", load_env_file=False)
            try:
                r = client.post(
                    "/api/v1/test/skintone-compare",
                    files={"image": ("medium.jpg", self.valid_jpeg, "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)
                j = r.json()
                self.assertTrue(j["success"])
                self.assertEqual(j["status"], "completed")
                self.assertIn("stage3a_production", j)
                self.assertIn("stage3a_v2_candidate", j)
                self.assertIn("agreement", j)

                self.assertEqual(
                    j["stage3a_production"]["model_id"],
                    "hist_gradient_boosting__class_weighted",
                )
                self.assertEqual(
                    j["stage3a_v2_candidate"]["model_id"],
                    "stage3a_v2__v2_group_capped_undersample_cw",
                )
                for key in ("stage3a_production", "stage3a_v2_candidate"):
                    m = j[key]
                    self.assertIn(m["label"], {"Light", "Medium", "Deep"})
                    self.assertIsInstance(m["confidence"], float)
                    self.assertEqual(set(m["probabilities"].keys()), {"Light", "Medium", "Deep"})
                    self.assertAlmostEqual(sum(m["probabilities"].values()), 1.0, places=2)
                    self.assertGreaterEqual(m["inference_ms"], 0.0)
            finally:
                api_module._engine.undertone_service = orig_svc

    def test_02_compare_rejects_quality_fail_before_inference(self) -> None:
        with TestClient(fastapi_app) as client:
            r = client.post(
                "/api/v1/test/skintone-compare",
                files={"image": ("dark.jpg", self.dark_jpeg, "image/jpeg")},
            )
            self.assertEqual(r.status_code, 422)
            j = r.json()
            self.assertFalse(j["success"])
            self.assertIn(j["error_code"], {"quality_failed", "no_face"})

    def test_03_compare_blocks_non_local_client_with_403(self) -> None:
        with TestClient(fastapi_app) as client:
            with patch.object(api_module, "_is_local_dev_request", return_value=False):
                r = client.post(
                    "/api/v1/test/skintone-compare",
                    files={"image": ("medium.jpg", self.valid_jpeg, "image/jpeg")},
                )
                self.assertEqual(r.status_code, 403)
                j = r.json()
                self.assertFalse(j["success"])
                self.assertEqual(j["error_code"], "local_testing_only")

    def test_04_analyze_uses_gemini_and_archived_local_checkpoints_remain_intact(self) -> None:
        import json
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from src.inference.gemini_personal_color import GeminiCombinedColorService
        from src.inference.mvp_pipeline import (
            PERSONAL_COLOR_MODEL_PATH,
            SKINTONE_STAGE3A_V2_PATH,
        )

        # Archived local models MUST still exist on disk intact
        self.assertTrue(SKINTONE_STAGE3A_FALLBACK_PATH.is_file())
        self.assertTrue(SKINTONE_STAGE3A_V2_PATH.is_file())
        self.assertTrue(PERSONAL_COLOR_MODEL_PATH.is_file())

        payload = json.dumps({
            "skin_tone": {"skin_tone": "Deep", "confidence": "high", "explanation": "Deep.", "quality_concern": [], "recommendation": ""},
            "undertone": {"undertone": "warm", "confidence": "medium", "explanation": "Warm.", "quality_concern": [], "recommendation": ""},
            "personal_color": {"season": "Autumn", "confidence": "medium", "value": "deep", "chroma": "muted", "contrast": "medium", "explanation": "Autumn.", "quality_concern": [], "recommendation": ""},
        })
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=payload)

        with TestClient(fastapi_app) as client:
            # Production engine must NOT load local models into RAM
            self.assertIsNone(api_module._engine.skintone_estimator)
            self.assertIsNone(api_module._engine.pc_model)

            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = GeminiCombinedColorService(
                client=mock_client, load_env_file=False, max_retries=0
            )
            try:
                r = client.post(
                    "/api/v1/analyze",
                    files={"image": ("medium.jpg", self.valid_jpeg, "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)
                j = r.json()
                self.assertTrue(j["success"])
                self.assertEqual(j["skin_tone"]["provider"], "gemini")
                self.assertEqual(j["skin_tone"]["label"], "Deep")
                self.assertEqual(j["undertone"]["provider"], "gemini")
                self.assertEqual(j["personal_color"]["provider"], "gemini")
            finally:
                api_module._engine.combined_gemini_service = orig_combined


if __name__ == "__main__":
    unittest.main(verbosity=2)
