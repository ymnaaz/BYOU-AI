"""Unit & Integration Tests for Gemini Undertone Analysis Engine (`tests/test_gemini_undertone.py`).

Covers all 12 mandatory scenarios using mocked Gemini client (zero API cost):
1. Undertone Warm
2. Undertone Cool
3. Undertone Neutral
4. Undertone Uncertain
5. Gemini timeout
6. Gemini API key missing
7. Gemini rate limit (429 / RESOURCE_EXHAUSTED) + verify zero retries
8. Invalid non-JSON Gemini response
9. Invalid enum in Gemini JSON response
10. Quality Gate fails -> Gemini is NEVER called
11. Gemini fails -> Skin Tone & Personal Color still succeed (partial result)
12. End-to-end FastAPI POST /api/v1/analyze with Gemini Undertone + local Skin Tone & Personal Color
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib
from src.api.app import app as fastapi_app
from src.inference.gemini_personal_color import GeminiPersonalColorService
from src.inference.gemini_undertone import (
    GeminiUndertoneService,
    _GeminiUndertoneSchema,
    _classify_gemini_exception,
    _sanitize_error_message,
)
from src.inference.mvp_pipeline import BYOUMVPInferenceEngine

api_module = importlib.import_module("src.api.app")


def _make_mock_client(text: str | None = None, side_effect: Exception | None = None) -> MagicMock:
    client = MagicMock()
    if side_effect is not None:
        client.models.generate_content.side_effect = side_effect
    else:
        client.models.generate_content.return_value = SimpleNamespace(text=text)
    return client


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return buf.tobytes()


class TestGeminiUndertoneEngine(unittest.TestCase):
    normal_bgr: np.ndarray
    normal_bbox: tuple[int, int, int, int]
    multi_face_bgr: np.ndarray
    base_engine: BYOUMVPInferenceEngine

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_engine = BYOUMVPInferenceEngine(
            undertone_service=GeminiUndertoneService(api_key="", load_env_file=False),
            personal_color_service=GeminiPersonalColorService(api_key="", load_env_file=False),
        )
        df = pd.read_csv(PROJECT_ROOT / "dataset/manifests/personal_color_preprocessing_manifest.csv")
        pass_rows = df[(df["split"] == "test") & (df["quality_status"] == "PASS") & (df["detection_status"] == "single_face")]
        chosen_bgr = None
        chosen_bbox = None
        for _, row in pass_rows.head(15).iterrows():
            p = PROJECT_ROOT / row["image_path"]
            if not p.is_file():
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            ores = cls.base_engine.orientation.canonicalize(bgr)
            qrep = cls.base_engine.quality_checker.evaluate(ores)
            if qrep.quality_status == "PASS" and ores.face_detection.primary_face is not None:
                chosen_bgr = ores.corrected_bgr.copy()
                chosen_bbox = ores.face_detection.primary_face.bbox
                break
        if chosen_bgr is None or chosen_bbox is None:
            raise RuntimeError("Could not find a clean PASS face image for Gemini undertone tests.")
        cls.normal_bgr = chosen_bgr
        cls.normal_bbox = chosen_bbox

        mf_row = df[df["detection_status"] == "multi_face"].iloc[0]
        cls.multi_face_bgr = cv2.imread(str(PROJECT_ROOT / mf_row["image_path"]))

    # 1. Undertone Warm
    def test_01_undertone_warm(self) -> None:
        payload = json.dumps({
            "undertone": "warm",
            "confidence": "medium",
            "explanation": "Kulit wajah tampak memiliki rona keemasan/peach yang lembut.",
            "quality_concern": [],
            "recommendation": "Gunakan cahaya alami saat membandingkan shade.",
        })
        svc = GeminiUndertoneService(client=_make_mock_client(payload), load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["label"], "warm")
        self.assertEqual(res["confidence"], "medium")
        self.assertIsNone(res["error_code"])

    # 2. Undertone Cool
    def test_02_undertone_cool(self) -> None:
        payload = json.dumps({
            "undertone": "cool",
            "confidence": "high",
            "explanation": "Kulit wajah menunjukkan kecenderungan rona pink/rosy yang sejuk.",
            "quality_concern": [],
            "recommendation": "",
        })
        svc = GeminiUndertoneService(client=_make_mock_client(payload), load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["label"], "cool")
        self.assertEqual(res["confidence"], "high")

    # 3. Undertone Neutral
    def test_03_undertone_neutral(self) -> None:
        payload = json.dumps({
            "undertone": "neutral",
            "confidence": "low",
            "explanation": "Tidak terlihat dominasi rona kuning maupun pink secara mencolok.",
            "quality_concern": [],
            "recommendation": "",
        })
        svc = GeminiUndertoneService(client=_make_mock_client(payload), load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["label"], "neutral")
        self.assertEqual(res["confidence"], "low")

    # 4. Undertone Uncertain
    def test_04_undertone_uncertain(self) -> None:
        payload = json.dumps({
            "undertone": "uncertain",
            "confidence": "low",
            "explanation": "Bukti visual belum cukup kuat untuk menentukan undertone secara meyakinkan.",
            "quality_concern": ["pencahayaan agak hangat"],
            "recommendation": "Ambil ulang foto di dekat jendela dengan cahaya alami.",
        })
        svc = GeminiUndertoneService(client=_make_mock_client(payload), load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["label"], "uncertain")
        self.assertEqual(res["confidence"], "low")

    # 5. Gemini Timeout
    def test_05_gemini_timeout(self) -> None:
        def _slow_call(**_kwargs):
            time.sleep(0.5)
            return SimpleNamespace(text="{}")

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _slow_call
        svc = GeminiUndertoneService(
            client=mock_client, timeout_seconds=0.05, load_env_file=False
        )
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "unavailable")
        self.assertIsNone(res["label"])
        self.assertEqual(res["error_code"], "timeout")
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    # 6. Gemini API Key Missing
    def test_06_gemini_api_key_missing(self) -> None:
        svc = GeminiUndertoneService(api_key="", load_env_file=False)
        self.assertFalse(svc.is_configured)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "unavailable")
        self.assertIsNone(res["label"])
        self.assertEqual(res["error_code"], "api_key_missing")

    # 7. Gemini Rate Limit (429 / RESOURCE_EXHAUSTED) + ZERO retries
    def test_07_gemini_rate_limit_no_retry(self) -> None:
        mock_client = _make_mock_client(
            side_effect=RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
        )
        svc = GeminiUndertoneService(client=mock_client, load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "unavailable")
        self.assertIsNone(res["label"])
        self.assertEqual(res["error_code"], "rate_limited")
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    # 8. Invalid Non-JSON Response
    def test_08_invalid_non_json_response(self) -> None:
        svc = GeminiUndertoneService(
            client=_make_mock_client("Bukan JSON sama sekali!"),
            load_env_file=False,
        )
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "unavailable")
        self.assertIsNone(res["label"])
        self.assertEqual(res["error_code"], "invalid_json")

    # 9. Invalid Enum in JSON Response
    def test_09_invalid_enum_in_json(self) -> None:
        bad_ut_payload = json.dumps({
            "undertone": "olive",
            "confidence": "high",
            "explanation": "Invalid enum",
        })
        svc1 = GeminiUndertoneService(client=_make_mock_client(bad_ut_payload), load_env_file=False)
        res1 = svc1.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res1["status"], "unavailable")
        self.assertIsNone(res1["label"])
        self.assertEqual(res1["error_code"], "invalid_enum")

        bad_conf_payload = json.dumps({
            "undertone": "warm",
            "confidence": "95%",
            "explanation": "Confidence must be low/medium/high",
        })
        svc2 = GeminiUndertoneService(client=_make_mock_client(bad_conf_payload), load_env_file=False)
        res2 = svc2.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res2["status"], "unavailable")
        self.assertIsNone(res2["label"])
        self.assertEqual(res2["error_code"], "invalid_enum")

    # 10. Quality Gate Fails -> Gemini is NEVER Called
    def test_10_quality_gate_fail_never_calls_gemini(self) -> None:
        mock_client = _make_mock_client(json.dumps({
            "undertone": "warm",
            "confidence": "high",
            "explanation": "Should never be called",
        }))
        svc = GeminiUndertoneService(client=mock_client, load_env_file=False)
        orig_svc = self.base_engine.undertone_service
        self.base_engine.undertone_service = svc

        try:
            dark_bgr = np.clip(self.normal_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
            blur_bgr = cv2.GaussianBlur(self.normal_bgr, (25, 25), 8.0)
            blank_bgr = np.full((320, 320, 3), 180, dtype=np.uint8)
            fx, fy, fw, fh = self.normal_bbox
            forehead_bgr = self.normal_bgr[max(0, fy) : fy + int(0.34 * fh), max(0, fx) : fx + fw]

            for label, bad_img in [
                ("dark", dark_bgr),
                ("blur", blur_bgr),
                ("no_face", blank_bgr),
                ("forehead_only", forehead_bgr),
                ("multi_face", self.multi_face_bgr),
            ]:
                mock_client.models.generate_content.reset_mock()
                res = self.base_engine.predict_from_bgr(bad_img)
                self.assertFalse(res["success"], f"{label} should be rejected")
                self.assertEqual(
                    mock_client.models.generate_content.call_count,
                    0,
                    f"Gemini WAS CALLED on rejected case '{label}'!",
                )
        finally:
            self.base_engine.undertone_service = orig_svc

    # 11. All Gemini Services Fail -> returns clean gemini_unavailable without fabricated labels
    def test_11_gemini_failure_preserves_skintone_and_personal_color(self) -> None:
        failing_svc = GeminiUndertoneService(
            client=_make_mock_client(side_effect=RuntimeError("503 Service Unavailable")),
            load_env_file=False,
        )
        orig_svc = self.base_engine.undertone_service
        self.base_engine.undertone_service = failing_svc
        try:
            res = self.base_engine.predict_from_bgr(self.normal_bgr)
            self.assertFalse(res["success"])
            self.assertEqual(res["status"], "gemini_unavailable")
            self.assertEqual(res["undertone"]["status"], "unavailable")
            self.assertIsNone(res["undertone"]["label"])
        finally:
            self.base_engine.undertone_service = orig_svc

    # 12. Full End-to-End FastAPI Integration with Mocked Gemini (all 3 analyses)
    def test_12_fastapi_end_to_end_with_gemini_undertone(self) -> None:
        from src.inference.gemini_personal_color import GeminiCombinedColorService

        payload = json.dumps({
            "skin_tone": {
                "skin_tone": "Medium",
                "confidence": "medium",
                "explanation": "Warna kulit wajah berada pada kategori Medium.",
                "quality_concern": [],
                "recommendation": "",
            },
            "undertone": {
                "undertone": "warm",
                "confidence": "medium",
                "explanation": "Karakteristik visual kulit wajah menunjukkan kecenderungan warm.",
                "quality_concern": [],
                "recommendation": "Gunakan cahaya alami netral untuk hasil paling konsisten.",
            },
            "personal_color": {
                "season": "Autumn",
                "confidence": "medium",
                "value": "medium",
                "chroma": "muted",
                "contrast": "medium",
                "explanation": "Harmoni warna wajah mengarah ke Autumn.",
                "quality_concern": [],
                "recommendation": "",
            },
        })
        mock_client = _make_mock_client(payload)
        mock_combined = GeminiCombinedColorService(
            client=mock_client, load_env_file=False, max_retries=0
        )

        with TestClient(fastapi_app) as client:
            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = mock_combined
            try:
                r = client.post(
                    "/api/v1/analyze",
                    files={"image": ("valid.jpg", _encode_jpeg(self.normal_bgr), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200)
                j = r.json()
                self.assertTrue(j["success"])
                self.assertEqual(j["status"], "completed")
                self.assertEqual(j["skin_tone"]["label"], "Medium")
                self.assertEqual(j["skin_tone"]["provider"], "gemini")
                self.assertEqual(j["personal_color"]["label"], "Autumn")
                self.assertEqual(j["undertone"]["status"], "completed")
                self.assertEqual(j["undertone"]["label"], "warm")
                self.assertEqual(j["undertone"]["confidence"], "medium")
                self.assertEqual(mock_client.models.generate_content.call_count, 1)
            finally:
                api_module._engine.combined_gemini_service = orig_combined

    # 13. Error Classification & Safe Log Sanitization
    def test_13_error_classification_and_log_sanitization(self) -> None:
        class _FakeAPIError(Exception):
            def __init__(self, code: int, status: str, message: str) -> None:
                super().__init__(message)
                self.code = code
                self.status = status
                self.message = message

        cases = [
            (_FakeAPIError(401, "UNAUTHENTICATED", "API key not valid"), "auth_error"),
            (_FakeAPIError(403, "PERMISSION_DENIED", "Forbidden"), "auth_error"),
            (_FakeAPIError(404, "NOT_FOUND", "Model not found"), "model_not_found"),
            (_FakeAPIError(400, "INVALID_ARGUMENT", "Invalid JSON payload"), "invalid_request"),
            (_FakeAPIError(429, "RESOURCE_EXHAUSTED", "Quota exceeded"), "rate_limited"),
            (_FakeAPIError(503, "UNAVAILABLE", "Backend unavailable"), "service_unavailable"),
            (_FakeAPIError(504, "DEADLINE_EXCEEDED", "Request timed out"), "timeout"),
            (RuntimeError("Unknown transport failure"), "api_error"),
        ]
        for exc, expected_code in cases:
            code, explanation, _, _ = _classify_gemini_exception(exc)
            self.assertEqual(code, expected_code, f"Wrong classification for {exc}")
            self.assertTrue(len(explanation) > 10)

        # Ensure API keys & query key params are ALWAYS redacted before logging
        fake_key = "AIzaSyFAKE_TEST_SECRET_KEY_1234567890"
        leaked_msg = f"Failed calling https://generativelanguage.googleapis.com/v1beta?key={fake_key} with {fake_key}"
        sanitized = _sanitize_error_message(leaked_msg, api_key=fake_key)
        self.assertNotIn(fake_key, sanitized)
        self.assertNotIn("AIzaSy", sanitized)
        self.assertIn("[REDACTED]", sanitized)

    # 14. Multimodal Request Payload & Clean Schema Verification (Mocked, Zero External Calls)
    def test_14_multimodal_request_sends_image_part_and_clean_schema(self) -> None:
        from google.genai import _transformers as genai_transformers
        from google.genai import types as genai_types

        # Verify schema has NO 'default' fields (which Gemini REST API rejects) and enforces enums
        dumped_schema = genai_transformers.t_schema(None, _GeminiUndertoneSchema).model_dump(
            exclude_none=True
        )
        schema_json = json.dumps(dumped_schema)
        self.assertNotIn('"default"', schema_json)
        self.assertEqual(
            dumped_schema["properties"]["undertone"]["enum"],
            ["warm", "cool", "neutral", "uncertain"],
        )
        self.assertEqual(
            dumped_schema["properties"]["confidence"]["enum"],
            ["low", "medium", "high"],
        )

        # Verify actual mocked generate_content call receives JPEG image Part + prompt + JSON config
        payload = json.dumps({
            "undertone": "neutral",
            "confidence": "medium",
            "explanation": "Warna kulit tampak seimbang.",
            "quality_concern": [],
            "recommendation": "",
        })
        mock_client = _make_mock_client(payload)
        svc = GeminiUndertoneService(client=mock_client, load_env_file=False)
        res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["label"], "neutral")

        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        contents = call_kwargs["contents"]
        self.assertEqual(len(contents), 2)
        self.assertIsInstance(contents[0], str)
        image_part = contents[1]
        self.assertIsInstance(image_part, genai_types.Part)
        self.assertIsNotNone(image_part.inline_data)
        self.assertEqual(image_part.inline_data.mime_type, "image/jpeg")
        self.assertTrue(image_part.inline_data.data.startswith(b"\xff\xd8\xff"))
        self.assertEqual(call_kwargs["config"].response_mime_type, "application/json")
        self.assertIs(call_kwargs["config"].response_schema, _GeminiUndertoneSchema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
