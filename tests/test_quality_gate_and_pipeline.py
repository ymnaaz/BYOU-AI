"""Comprehensive Unit & Integration Tests for BYOU-AI Quality Gate & MVP Pipeline.

Covers:
- All 11 mandatory Quality Gate scenarios (normal, very dark, overexposed, extreme shadow,
  forehead-only, significantly cropped face, no-face, severe blur, slight tilt,
  hijab-framed complete face, multi-face)
- Color cast rejection (yellow & blue cast)
- Skin ROI single-zone rejection (forehead-only must NOT be usable)
- Error message completeness (no raw technical flags leaked)
- Spy/mock verification that Skin Tone & Personal Color models are NEVER called when Quality Gate fails
- FastAPI endpoint integration & Flutter response schema compatibility
"""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import app
from src.inference.gemini_personal_color import GeminiPersonalColorService
from src.inference.gemini_undertone import GeminiUndertoneService
from src.inference.mvp_pipeline import (
    BLOCKING_REVIEW_REASONS,
    BYOUMVPInferenceEngine,
    REASON_MESSAGES_ID,
    _translate_reason,
)
from src.preprocessing import (
    DEFAULT_PREPROCESSING_CONFIG,
    SkinROIExtractor,
    SkinROIResult,
)


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to encode test image to JPEG")
    return buf.tobytes()


def _rotate_image(bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _apply_hijab_frame(bgr: np.ndarray, face_bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Mask hair, ears, top hairline, and neck with solid fabric color to simulate hijab framing
    while keeping forehead center, both eyes, nose, both cheeks, mouth, and chin visible.
    """
    out = bgr.copy()
    h, w = out.shape[:2]
    fx, fy, fw, fh = face_bbox
    fabric_color = (95, 75, 110)  # muted mauve hijab fabric

    # Cover top hair/head area above upper forehead (leave inner forehead intact)
    top_cover_y = max(0, int(fy + 0.06 * fh))
    out[:top_cover_y, :] = fabric_color

    # Cover left & right outer head/ears outside face cheeks
    left_cover_x = max(0, int(fx - 0.04 * fw))
    right_cover_x = min(w, int(fx + 1.04 * fw))
    out[:, :left_cover_x] = fabric_color
    out[:, right_cover_x:] = fabric_color

    # Cover neck/chest area below chin
    bottom_cover_y = min(h, int(fy + 1.06 * fh))
    out[bottom_cover_y:, :] = fabric_color
    return out


class TestBYOUQualityGateAndPipeline(unittest.TestCase):
    engine: BYOUMVPInferenceEngine
    normal_bgr: np.ndarray
    normal_bbox: tuple[int, int, int, int]
    multi_face_bgr: np.ndarray

    @classmethod
    def setUpClass(cls) -> None:
        import json
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from src.inference.gemini_personal_color import GeminiCombinedColorService

        # Use mocked Gemini combined service (zero external API calls during unit tests)
        mock_payload = json.dumps({
            "skin_tone": {"skin_tone": "Medium", "confidence": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
            "undertone": {"undertone": "warm", "confidence": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
            "personal_color": {"season": "Autumn", "confidence": "medium", "value": "medium", "chroma": "muted", "contrast": "medium", "explanation": "Mock.", "quality_concern": [], "recommendation": ""},
        })
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=mock_payload)
        cls._mock_combined_svc = GeminiCombinedColorService(
            client=mock_client, load_env_file=False, max_retries=0
        )
        cls.engine = BYOUMVPInferenceEngine(
            combined_gemini_service=cls._mock_combined_svc,
        )
        manifest_path = PROJECT_ROOT / "dataset/manifests/personal_color_preprocessing_manifest.csv"
        df = pd.read_csv(manifest_path)

        # Pick a clean real PASS test face
        pass_rows = df[(df["split"] == "test") & (df["quality_status"] == "PASS") & (df["detection_status"] == "single_face")]
        chosen_bgr = None
        chosen_bbox = None
        for _, row in pass_rows.head(15).iterrows():
            img_path = PROJECT_ROOT / row["image_path"]
            if not img_path.is_file():
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            ores = cls.engine.orientation.canonicalize(bgr)
            qrep = cls.engine.quality_checker.evaluate(ores)
            if qrep.quality_status == "PASS" and ores.face_detection.primary_face is not None:
                chosen_bgr = ores.corrected_bgr.copy()
                chosen_bbox = ores.face_detection.primary_face.bbox
                break
        if chosen_bgr is None or chosen_bbox is None:
            raise RuntimeError("Could not find a clean PASS face image in dataset manifest for testing.")
        cls.normal_bgr = chosen_bgr
        cls.normal_bbox = chosen_bbox

        # Pick a real multi-face image from dataset manifest
        mf_row = df[df["detection_status"] == "multi_face"].iloc[0]
        cls.multi_face_bgr = cv2.imread(str(PROJECT_ROOT / mf_row["image_path"]))
        if cls.multi_face_bgr is None:
            raise RuntimeError("Could not load real multi_face image from dataset manifest.")

    # ------------------------------------------------------------------
    # 11 MANDATORY QUALITY GATE SCENARIOS
    # ------------------------------------------------------------------
    def test_01_normal_even_lighting_passes(self) -> None:
        res = self.engine.predict_from_bgr(self.normal_bgr)
        self.assertTrue(res["success"], f"Expected PASS, got: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["image_quality"]["status"], "pass")
        self.assertIn(res["skin_tone"]["label"], {"Light", "Medium", "Deep"})
        self.assertIn(res["personal_color"]["status"], {"completed", "uncertain", "unavailable"})
        self.assertIn(res["undertone"]["status"], {"completed", "uncertain", "unavailable"})

    def test_02_very_dark_image_fails(self) -> None:
        dark_bgr = np.clip(self.normal_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(dark_bgr)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_03_overexposed_image_fails(self) -> None:
        bright_bgr = np.clip(self.normal_bgr.astype(np.float32) * 1.25 + 88.0, 0, 255).astype(np.uint8)
        res = self.engine.predict_from_bgr(bright_bgr)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face", "orientation_uncertain"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_04_extreme_shadow_rejected(self) -> None:
        shadow_bgr = self.normal_bgr.copy().astype(np.float32)
        fx, fy, fw, fh = self.normal_bbox
        mid_x = fx + fw // 2
        # Heavy shadow on right half of image/face, bright on left half
        shadow_bgr[:, mid_x:] *= 0.18
        shadow_bgr[:, :mid_x] = np.clip(shadow_bgr[:, :mid_x] * 1.15, 0, 255)
        shadow_u8 = shadow_bgr.astype(np.uint8)

        res = self.engine.predict_from_bgr(shadow_u8)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face", "skin_roi_invalid"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_05_forehead_only_fails(self) -> None:
        fx, fy, fw, fh = self.normal_bbox
        h, w = self.normal_bgr.shape[:2]
        # Crop strictly around forehead (upper 34% of face)
        y1 = max(0, fy - int(0.10 * fh))
        y2 = min(h, fy + int(0.34 * fh))
        x1 = max(0, fx - int(0.10 * fw))
        x2 = min(w, fx + fw + int(0.10 * fw))
        forehead_crop = self.normal_bgr[y1:y2, x1:x2]

        res = self.engine.predict_from_bgr(forehead_crop)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"no_face", "quality_failed", "skin_roi_invalid"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_06_significantly_cropped_face_fails(self) -> None:
        fx, fy, fw, fh = self.normal_bbox
        h, w = self.normal_bgr.shape[:2]
        # Cut off lower 45% of face (mouth and chin missing)
        y1 = max(0, fy - int(0.15 * fh))
        y2 = min(h, fy + int(0.58 * fh))
        x1 = max(0, fx - int(0.15 * fw))
        x2 = min(w, fx + fw + int(0.15 * fw))
        cropped_face = self.normal_bgr[y1:y2, x1:x2]

        res = self.engine.predict_from_bgr(cropped_face)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face", "skin_roi_invalid"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_07_no_face_image_fails(self) -> None:
        blank = np.full((360, 360, 3), 175, dtype=np.uint8)
        res = self.engine.predict_from_bgr(blank)
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "no_face")
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_08_severe_blur_fails(self) -> None:
        blurred = cv2.GaussianBlur(self.normal_bgr, (25, 25), 8.0)
        res = self.engine.predict_from_bgr(blurred)
        self.assertFalse(res["success"])
        self.assertIn(res["status"], {"quality_failed", "no_face"})
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    def test_09_slight_tilt_complete_face_passes(self) -> None:
        tilted = _rotate_image(self.normal_bgr, 12.0)
        res = self.engine.predict_from_bgr(tilted)
        self.assertTrue(res["success"], f"Expected slight tilt PASS, got: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")
        self.assertIn(res["skin_tone"]["label"], {"Light", "Medium", "Deep"})
        self.assertIn(res["personal_color"]["status"], {"completed", "uncertain", "unavailable"})

    def test_10_hijab_framed_complete_face_passes(self) -> None:
        hijab_bgr = _apply_hijab_frame(self.normal_bgr, self.normal_bbox)
        res = self.engine.predict_from_bgr(hijab_bgr)
        self.assertTrue(res["success"], f"Expected hijab-framed face PASS, got: {res['status']} | {res['message']}")
        self.assertEqual(res["status"], "completed")
        self.assertIn(res["skin_tone"]["label"], {"Light", "Medium", "Deep"})
        self.assertIn(res["personal_color"]["status"], {"completed", "uncertain", "unavailable"})

    def test_11_multi_face_rejected(self) -> None:
        res = self.engine.predict_from_bgr(self.multi_face_bgr)
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "multi_face")
        self.assertIsNone(res["skin_tone"])
        self.assertIsNone(res["personal_color"])

    # ------------------------------------------------------------------
    # ADDITIONAL UNIT TESTS: COLOR CAST, SKIN ROI, ERROR MESSAGES
    # ------------------------------------------------------------------
    def test_color_cast_yellow_and_blue_rejected(self) -> None:
        # Extreme blue cast (boost B channel, suppress R)
        blue_cast = self.normal_bgr.copy().astype(np.float32)
        blue_cast[:, :, 0] = np.clip(blue_cast[:, :, 0] * 1.6 + 45.0, 0, 255)
        blue_cast[:, :, 2] = np.clip(blue_cast[:, :, 2] * 0.65, 0, 255)
        res_blue = self.engine.predict_from_bgr(blue_cast.astype(np.uint8))
        self.assertFalse(res_blue["success"])
        self.assertIn(res_blue["status"], {"quality_failed", "skin_roi_invalid"})

        # Extreme yellow cast (suppress B channel heavily, boost R & G)
        yellow_cast = self.normal_bgr.copy().astype(np.float32)
        yellow_cast[:, :, 0] = np.clip(yellow_cast[:, :, 0] * 0.25, 0, 255)
        yellow_cast[:, :, 1] = np.clip(yellow_cast[:, :, 1] * 1.15 + 20.0, 0, 255)
        yellow_cast[:, :, 2] = np.clip(yellow_cast[:, :, 2] * 1.25 + 25.0, 0, 255)
        res_yellow = self.engine.predict_from_bgr(yellow_cast.astype(np.uint8))
        self.assertFalse(res_yellow["success"])
        self.assertIn(res_yellow["status"], {"quality_failed", "skin_roi_invalid"})

    def test_skin_roi_single_zone_forehead_only_is_not_usable(self) -> None:
        """One valid skin zone (e.g., forehead only) MUST NOT be accepted as usable."""
        ores = self.engine.orientation.canonicalize(self.normal_bgr)
        masked_bgr = ores.corrected_bgr.copy()
        fx, fy, fw, fh = ores.face_detection.primary_face.bbox
        # Occlude cheeks and jaw completely with non-skin pure blue paint, leaving ONLY forehead skin
        occlude_y1 = fy + int(0.32 * fh)
        masked_bgr[occlude_y1 : fy + fh, fx : fx + fw] = (255, 20, 20)
        from dataclasses import replace

        roi_res: SkinROIResult = self.engine.skin_roi_extractor.extract(
            replace(ores, corrected_bgr=masked_bgr),
            build_tile=False,
        )
        self.assertEqual(roi_res.valid_zone_count, 1)
        self.assertTrue(roi_res.zones["forehead"].valid)
        self.assertFalse(roi_res.is_usable)
        self.assertEqual(roi_res.skin_roi_status, "INSUFFICIENT_SKIN_ZONES")

    def test_all_quality_flags_have_indonesian_user_messages(self) -> None:
        expected_flags = [
            "no_face",
            "multi_face",
            "low_face_confidence_fail",
            "low_face_confidence",
            "orientation_uncertain",
            "high_head_roll",
            "incomplete_face",
            "face_partially_clipped",
            "extreme_tight_crop",
            "tiny_face_fail",
            "small_face",
            "underexposed_fail",
            "underexposed",
            "overexposed_fail",
            "overexposed",
            "uneven_lighting_fail",
            "uneven_lighting",
            "extreme_shadow_fail",
            "extreme_shadow",
            "color_cast_fail",
            "color_cast",
            "severe_blur",
            "blurry",
            "low_resolution_fail",
            "low_resolution",
            "severe_black_border",
            "black_border",
            "severe_watermark_artifact",
            "watermark_near_face",
            "watermark_or_text_artifact",
            "corrupt_or_unreadable",
            "skin_roi_invalid",
        ]
        for flag in expected_flags:
            self.assertIn(flag, REASON_MESSAGES_ID, f"Missing REASON_MESSAGES_ID entry for {flag}")
            msg = _translate_reason(flag)
            self.assertNotEqual(msg, flag)
            self.assertNotIn("_", msg)

    # ------------------------------------------------------------------
    # SPY / MOCK VERIFICATION: GEMINI NEVER CALLED WHEN QUALITY GATE FAILS
    # ------------------------------------------------------------------
    def test_models_not_called_when_quality_gate_fails_and_called_when_passes(self) -> None:
        from unittest.mock import patch

        # Production engine must NOT load local models into RAM
        self.assertIsNone(self.engine.skintone_estimator)
        self.assertIsNone(self.engine.pc_model)

        with patch.object(
            self.engine.combined_gemini_service,
            "analyze_face_bgr",
            wraps=self.engine.combined_gemini_service.analyze_face_bgr,
        ) as gemini_spy:
            # 1. Failing cases -> ZERO Gemini calls!
            dark_bgr = np.clip(self.normal_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
            blurred_bgr = cv2.GaussianBlur(self.normal_bgr, (25, 25), 8.0)
            blank_bgr = np.full((320, 320, 3), 180, dtype=np.uint8)
            fx, fy, fw, fh = self.normal_bbox
            forehead_bgr = self.normal_bgr[max(0, fy) : fy + int(0.34 * fh), max(0, fx) : fx + fw]

            for label, bad_img in [
                ("dark", dark_bgr),
                ("blur", blurred_bgr),
                ("no_face", blank_bgr),
                ("forehead_only", forehead_bgr),
                ("multi_face", self.multi_face_bgr),
            ]:
                gemini_spy.reset_mock()
                res = self.engine.predict_from_bgr(bad_img)
                self.assertFalse(res["success"], f"Case {label} unexpectedly succeeded")
                self.assertEqual(
                    gemini_spy.call_count,
                    0,
                    f"Gemini WAS CALLED on failed case '{label}'!",
                )

            # 2. Passing case -> Gemini called exactly ONCE for all 3 analyses!
            gemini_spy.reset_mock()
            ok_res = self.engine.predict_from_bgr(self.normal_bgr)
            self.assertTrue(ok_res["success"], f"Normal photo failed: {ok_res['status']} | {ok_res['message']}")
            self.assertEqual(gemini_spy.call_count, 1)

    # ------------------------------------------------------------------
    # FASTAPI INTEGRATION & FLUTTER CONTRACT COMPATIBILITY
    # ------------------------------------------------------------------
    def test_fastapi_endpoints_and_flutter_contract(self) -> None:
        import importlib
        api_module = importlib.import_module("src.api.app")
        with TestClient(app) as client:
            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = self._mock_combined_svc
            try:
                r_health = client.get("/api/v1/health")
                self.assertEqual(r_health.status_code, 200)
                h_json = r_health.json()
                self.assertTrue(h_json["models_loaded"])
                self.assertFalse(h_json["components"]["local_models_loaded_in_production"])
                self.assertIn(
                    h_json["components"]["undertone"],
                    {"gemini_configured", "gemini_not_configured"},
                )

                # Valid photo -> 200 with full Flutter-compatible fields from Gemini
                r_ok = client.post(
                    "/api/v1/analyze",
                    files={"image": ("normal.jpg", _encode_jpeg(self.normal_bgr), "image/jpeg")},
                )
                self.assertEqual(r_ok.status_code, 200)
                ok_j = r_ok.json()
                self.assertTrue(ok_j["success"])
                self.assertEqual(ok_j["status"], "completed")
                self.assertIn(ok_j["skin_tone"]["label"], {"Light", "Medium", "Deep"})
                self.assertEqual(ok_j["skin_tone"]["provider"], "gemini")
                self.assertEqual(ok_j["personal_color"]["provider"], "gemini")
                self.assertEqual(ok_j["undertone"]["provider"], "gemini")
                self.assertEqual(ok_j["quality_status"], "pass")
                self.assertIsNone(ok_j["error_code"])

                # Very dark photo -> 422 with user-friendly Indonesian message and null predictions
                dark_bgr = np.clip(self.normal_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
                r_dark = client.post(
                    "/api/v1/analyze",
                    files={"image": ("dark.jpg", _encode_jpeg(dark_bgr), "image/jpeg")},
                )
                self.assertEqual(r_dark.status_code, 422)
                dark_j = r_dark.json()
                self.assertFalse(dark_j["success"])
                self.assertIsNone(dark_j["skin_tone"])
                self.assertIsNone(dark_j["personal_color"])
                self.assertEqual(dark_j["undertone"]["status"], "unavailable")
                self.assertIsNone(dark_j["undertone"]["label"])
                self.assertNotIn("_", dark_j["message"])
            finally:
                api_module._engine.combined_gemini_service = orig_combined


if __name__ == "__main__":
    unittest.main(verbosity=2)
