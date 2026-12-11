"""Unit & Integration Tests for Gemini Personal Color & Combined Pipeline (`tests/test_gemini_personal_color.py`).

All Gemini calls are mocked (zero API cost, zero external photo transmission).
Covers:
1. Personal Color Spring, Summer, Autumn, Winter, Uncertain
2. Invalid non-JSON and invalid enum responses
3. Timeout and rate limit (429, zero retries)
4. Quality Gate fails -> neither Gemini Undertone nor Gemini Personal Color is called
5. Partial failure isolation:
   - Personal Color fails -> Skin Tone & Undertone still succeed
   - Undertone fails -> Skin Tone & Personal Color still succeed
6. Full end-to-end FastAPI POST /api/v1/analyze with mocked Gemini Undertone + Gemini Personal Color + local Skin Tone
7. Schema cleanliness (no `default` keys in serialized Gemini response_schema) & Flutter numeric-confidence compatibility
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import app as fastapi_app
from src.inference.gemini_personal_color import (
    GeminiCombinedColorService,
    GeminiPersonalColorService,
    _GeminiCombinedColorSchema,
    _GeminiPersonalColorSchema,
)
from src.inference.gemini_undertone import GeminiUndertoneService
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


class TestGeminiPersonalColorAndPipeline(unittest.TestCase):
    normal_bgr: np.ndarray
    base_engine: BYOUMVPInferenceEngine

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_engine = BYOUMVPInferenceEngine(
            undertone_service=GeminiUndertoneService(api_key="", load_env_file=False),
            personal_color_service=GeminiPersonalColorService(api_key="", load_env_file=False),
        )
        df = pd.read_csv(PROJECT_ROOT / "dataset/manifests/personal_color_preprocessing_manifest.csv")
        pass_rows = df[(df["split"] == "test") & (df["quality_status"] == "PASS") & (df["detection_status"] == "single_face")]
        for _, row in pass_rows.head(15).iterrows():
            p = PROJECT_ROOT / row["image_path"]
            if not p.is_file():
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            ores = cls.base_engine.orientation.canonicalize(bgr)
            qrep = cls.base_engine.quality_checker.evaluate(ores)
            if qrep.quality_status == "PASS":
                cls.normal_bgr = ores.corrected_bgr.copy()
                return
        raise RuntimeError("Could not find a clean PASS face image for Gemini PC tests.")

    def test_01_personal_color_four_seasons_and_uncertain(self) -> None:
        for season, expected_status in [
            ("Spring", "completed"),
            ("Summer", "completed"),
            ("Autumn", "completed"),
            ("Winter", "completed"),
            ("Uncertain", "uncertain"),
        ]:
            payload = json.dumps({
                "season": season,
                "confidence": "medium" if season != "Uncertain" else "low",
                "value": "medium",
                "chroma": "clear" if season in ("Spring", "Winter") else "muted",
                "contrast": "high" if season == "Winter" else "medium",
                "explanation": f"Estimasi visual mengarah ke {season}.",
                "quality_concern": [],
                "recommendation": "",
            })
            svc = GeminiPersonalColorService(client=_make_mock_client(payload), load_env_file=False)
            res = svc.analyze_face_bgr(self.normal_bgr)
            self.assertEqual(res["status"], expected_status)
            self.assertEqual(res["label"], season)
            # Numeric confidence must remain None (no fabricated probability)
            self.assertIsNone(res["confidence"])
            self.assertIn(res["confidence_level"], {"low", "medium", "high"})
            self.assertEqual(res["provider"], "gemini")
            self.assertIsNone(res["error_code"])

    def test_02_invalid_json_and_invalid_enum(self) -> None:
        svc_bad_json = GeminiPersonalColorService(
            client=_make_mock_client("Bukan JSON"), load_env_file=False
        )
        r1 = svc_bad_json.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(r1["status"], "unavailable")
        self.assertIsNone(r1["label"])
        self.assertEqual(r1["error_code"], "invalid_json")

        bad_enum = json.dumps({
            "season": "Warm Autumn",
            "confidence": "high",
            "value": "medium",
            "chroma": "muted",
            "contrast": "medium",
            "explanation": "Invalid 12-season label",
            "quality_concern": [],
            "recommendation": "",
        })
        svc_bad_enum = GeminiPersonalColorService(
            client=_make_mock_client(bad_enum), load_env_file=False
        )
        r2 = svc_bad_enum.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(r2["status"], "unavailable")
        self.assertIsNone(r2["label"])
        self.assertEqual(r2["error_code"], "invalid_enum")

    def test_03_timeout_and_rate_limit_no_retry(self) -> None:
        def _slow(**_kwargs):
            time.sleep(0.4)
            return SimpleNamespace(text="{}")

        slow_client = MagicMock()
        slow_client.models.generate_content.side_effect = _slow
        svc_t = GeminiPersonalColorService(
            client=slow_client, timeout_seconds=0.05, load_env_file=False
        )
        rt = svc_t.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(rt["status"], "unavailable")
        self.assertEqual(rt["error_code"], "timeout")
        self.assertEqual(slow_client.models.generate_content.call_count, 1)

        rl_client = _make_mock_client(side_effect=RuntimeError("429 RESOURCE_EXHAUSTED"))
        svc_rl = GeminiPersonalColorService(client=rl_client, load_env_file=False)
        rr = svc_rl.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(rr["status"], "unavailable")
        self.assertEqual(rr["error_code"], "rate_limited")
        self.assertEqual(rl_client.models.generate_content.call_count, 1)

    def test_04_quality_gate_fail_never_calls_gemini_pc_or_undertone(self) -> None:
        ut_client = _make_mock_client("{}")
        pc_client = _make_mock_client("{}")
        orig_ut = self.base_engine.undertone_service
        orig_pc = self.base_engine.personal_color_service
        self.base_engine.undertone_service = GeminiUndertoneService(client=ut_client, load_env_file=False)
        self.base_engine.personal_color_service = GeminiPersonalColorService(client=pc_client, load_env_file=False)
        try:
            dark_bgr = np.clip(self.normal_bgr.astype(np.float32) * 0.20, 0, 255).astype(np.uint8)
            res = self.base_engine.predict_from_bgr(dark_bgr)
            self.assertFalse(res["success"])
            self.assertEqual(ut_client.models.generate_content.call_count, 0)
            self.assertEqual(pc_client.models.generate_content.call_count, 0)
        finally:
            self.base_engine.undertone_service = orig_ut
            self.base_engine.personal_color_service = orig_pc

    def test_05_partial_failure_isolation_between_undertone_and_personal_color(self) -> None:
        ut_ok_json = json.dumps({
            "undertone": "cool",
            "confidence": "medium",
            "explanation": "Cenderung cool.",
            "quality_concern": [],
            "recommendation": "",
        })
        pc_ok_json = json.dumps({
            "season": "Summer",
            "confidence": "medium",
            "value": "light",
            "chroma": "muted",
            "contrast": "low",
            "explanation": "Cenderung Summer.",
            "quality_concern": [],
            "recommendation": "",
        })
        orig_ut = self.base_engine.undertone_service
        orig_pc = self.base_engine.personal_color_service
        try:
            # Case A: Personal Color fails -> Skin Tone & Undertone still succeed
            self.base_engine.undertone_service = GeminiUndertoneService(
                client=_make_mock_client(ut_ok_json), load_env_file=False
            )
            self.base_engine.personal_color_service = GeminiPersonalColorService(
                client=_make_mock_client(side_effect=RuntimeError("503 UNAVAILABLE")),
                load_env_file=False,
            )
            r_a = self.base_engine.predict_from_bgr(self.normal_bgr)
            self.assertTrue(r_a["success"])
            self.assertEqual(r_a["undertone"]["status"], "completed")
            self.assertEqual(r_a["undertone"]["label"], "cool")
            self.assertEqual(r_a["personal_color"]["status"], "unavailable")
            self.assertIsNone(r_a["personal_color"]["label"])

            # Case B: Undertone fails -> Personal Color still succeeds
            self.base_engine.undertone_service = GeminiUndertoneService(
                client=_make_mock_client(side_effect=RuntimeError("503 UNAVAILABLE")),
                load_env_file=False,
            )
            self.base_engine.personal_color_service = GeminiPersonalColorService(
                client=_make_mock_client(pc_ok_json), load_env_file=False
            )
            r_b = self.base_engine.predict_from_bgr(self.normal_bgr)
            self.assertTrue(r_b["success"])
            self.assertEqual(r_b["undertone"]["status"], "unavailable")
            self.assertIsNone(r_b["undertone"]["label"])
            self.assertEqual(r_b["personal_color"]["status"], "completed")
            self.assertEqual(r_b["personal_color"]["label"], "Summer")
        finally:
            self.base_engine.undertone_service = orig_ut
            self.base_engine.personal_color_service = orig_pc

    def test_06_full_fastapi_integration_and_schema_cleanliness(self) -> None:
        from google.genai import _transformers as genai_transformers

        dumped = genai_transformers.t_schema(None, _GeminiPersonalColorSchema).model_dump(exclude_none=True)
        self.assertNotIn('"default"', json.dumps(dumped))
        self.assertEqual(
            dumped["properties"]["season"]["enum"],
            ["Spring", "Summer", "Autumn", "Winter", "Uncertain"],
        )

        combined_json = json.dumps({
            "skin_tone": {
                "skin_tone": "Light",
                "confidence": "high",
                "explanation": "Kulit wajah termasuk Light.",
                "quality_concern": [],
                "recommendation": "",
            },
            "undertone": {
                "undertone": "warm",
                "confidence": "medium",
                "explanation": "Cenderung warm.",
                "quality_concern": [],
                "recommendation": "",
            },
            "personal_color": {
                "season": "Spring",
                "confidence": "high",
                "value": "light",
                "chroma": "clear",
                "contrast": "medium",
                "explanation": "Cenderung Spring.",
                "quality_concern": [],
                "recommendation": "",
            },
        })
        with TestClient(fastapi_app) as client:
            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = GeminiCombinedColorService(
                client=_make_mock_client(combined_json), load_env_file=False, max_retries=0
            )
            try:
                r = client.post(
                    "/api/v1/analyze",
                    files={"image": ("valid.jpg", _encode_jpeg(self.normal_bgr), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)
                j = r.json()
                self.assertTrue(j["success"])
                self.assertEqual(j["skin_tone"]["label"], "Light")
                self.assertEqual(j["skin_tone"]["provider"], "gemini")
                self.assertEqual(j["undertone"]["status"], "completed")
                self.assertEqual(j["undertone"]["label"], "warm")
                self.assertEqual(j["personal_color"]["status"], "completed")
                self.assertEqual(j["personal_color"]["label"], "Spring")
                self.assertIsNone(j["personal_color"]["confidence"])
                self.assertEqual(j["personal_color"]["confidence_level"], "high")
            finally:
                api_module._engine.combined_gemini_service = orig_combined

    def test_07_single_request_combined_gemini_all_3_and_partial_enum_isolation(self) -> None:
        from google.genai import _transformers as genai_transformers

        # Verify combined schema has zero default fields and includes skin_tone/undertone/personal_color
        dumped = genai_transformers.t_schema(None, _GeminiCombinedColorSchema).model_dump(
            exclude_none=True
        )
        self.assertNotIn('"default"', json.dumps(dumped))
        self.assertIn("skin_tone", dumped["properties"])
        self.assertIn("undertone", dumped["properties"])
        self.assertIn("personal_color", dumped["properties"])

        # 1) All 3 valid in a SINGLE Gemini request
        combined_ok = json.dumps({
            "skin_tone": {
                "skin_tone": "Deep",
                "confidence": "high",
                "explanation": "Warna kulit alami wajah termasuk Deep.",
                "quality_concern": [],
                "recommendation": "",
            },
            "undertone": {
                "undertone": "cool",
                "confidence": "medium",
                "explanation": "Rona kulit wajah cenderung sejuk.",
                "quality_concern": [],
                "recommendation": "",
            },
            "personal_color": {
                "season": "Summer",
                "confidence": "medium",
                "value": "medium",
                "chroma": "muted",
                "contrast": "low",
                "explanation": "Harmoni warna lembut dan sejuk mengarah ke Summer.",
                "quality_concern": [],
                "recommendation": "",
            },
        })
        mock_client = _make_mock_client(combined_ok)
        svc = GeminiCombinedColorService(client=mock_client, load_env_file=False, max_retries=0)
        st_res, ut_res, pc_res = svc.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(st_res["status"], "completed")
        self.assertEqual(st_res["label"], "Deep")
        self.assertEqual(st_res["provider"], "gemini")
        self.assertEqual(ut_res["status"], "completed")
        self.assertEqual(ut_res["label"], "cool")
        self.assertEqual(pc_res["status"], "completed")
        self.assertEqual(pc_res["label"], "Summer")
        self.assertIsNone(pc_res["confidence"])
        self.assertEqual(pc_res["confidence_level"], "medium")

        # 2) Partial invalid enum: skin_tone="Dark" (forbidden!) & personal_color invalid -> undertone STILL succeeds
        combined_partial_bad = json.dumps({
            "skin_tone": {
                "skin_tone": "Dark",  # forbidden label, must use Deep
                "confidence": "high",
                "explanation": "Invalid label Dark.",
                "quality_concern": [],
                "recommendation": "",
            },
            "undertone": {
                "undertone": "warm",
                "confidence": "high",
                "explanation": "Nuansa golden terlihat jelas.",
                "quality_concern": [],
                "recommendation": "",
            },
            "personal_color": {
                "season": "Soft Autumn",  # invalid enum
                "confidence": "high",
                "value": "medium",
                "chroma": "muted",
                "contrast": "low",
                "explanation": "Invalid sub-season.",
                "quality_concern": [],
                "recommendation": "",
            },
        })
        svc_bad = GeminiCombinedColorService(
            client=_make_mock_client(combined_partial_bad), load_env_file=False, max_retries=0
        )
        st_res2, ut_res2, pc_res2 = svc_bad.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(st_res2["status"], "unavailable")
        self.assertIsNone(st_res2["label"])
        self.assertEqual(st_res2["error_code"], "invalid_enum")
        self.assertEqual(ut_res2["status"], "completed")
        self.assertEqual(ut_res2["label"], "warm")
        self.assertEqual(pc_res2["status"], "unavailable")
        self.assertIsNone(pc_res2["label"])
        self.assertEqual(pc_res2["error_code"], "invalid_enum")

        # 3) FastAPI /api/v1/analyze using default single combined request
        mock_api_client = _make_mock_client(combined_ok)
        with TestClient(fastapi_app) as client:
            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = GeminiCombinedColorService(
                client=mock_api_client, load_env_file=False, max_retries=0
            )
            try:
                r = client.post(
                    "/api/v1/analyze",
                    files={"image": ("valid.jpg", _encode_jpeg(self.normal_bgr), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(mock_api_client.models.generate_content.call_count, 1)
                j = r.json()
                self.assertTrue(j["success"])
                self.assertEqual(j["skin_tone"]["label"], "Deep")
                self.assertEqual(j["skin_tone"]["provider"], "gemini")
                self.assertEqual(j["undertone"]["label"], "cool")
                self.assertEqual(j["personal_color"]["label"], "Summer")

                m = client.get("/api/v1/model-info").json()
                self.assertEqual(m["gemini_execution_mode"], "single_combined_request_all_3")
                self.assertEqual(m["skin_tone"]["provider"], "gemini")
                self.assertFalse(m["skin_tone"]["archived_local_models"]["loaded_in_production"])
                self.assertTrue(m["cloud_ready"])
            finally:
                api_module._engine.combined_gemini_service = orig_combined

    def test_09_retry_exponential_backoff_and_503_on_persistent_failure(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        ok_json = json.dumps({
            "skin_tone": {"skin_tone": "Medium", "confidence": "medium", "explanation": "Medium.", "quality_concern": [], "recommendation": ""},
            "undertone": {"undertone": "neutral", "confidence": "medium", "explanation": "Neutral.", "quality_concern": [], "recommendation": ""},
            "personal_color": {"season": "Winter", "confidence": "medium", "value": "medium", "chroma": "clear", "contrast": "high", "explanation": "Winter.", "quality_concern": [], "recommendation": ""},
        })

        # Case 1: 1st attempt hits transient 503 Service Unavailable, 2nd attempt succeeds!
        flaky_client = MagicMock()
        flaky_client.models.generate_content.side_effect = [
            RuntimeError("503 Service Unavailable"),
            SimpleNamespace(text=ok_json),
        ]
        svc_flaky = GeminiCombinedColorService(
            client=flaky_client, load_env_file=False, max_retries=2, backoff_seconds=0.01
        )
        st_r, ut_r, pc_r = svc_flaky.analyze_face_bgr(self.normal_bgr)
        self.assertEqual(flaky_client.models.generate_content.call_count, 2)
        self.assertEqual(st_r["label"], "Medium")
        self.assertEqual(ut_r["label"], "neutral")
        self.assertEqual(pc_r["label"], "Winter")

        # Case 2: Persistent 503 across all attempts -> FastAPI returns 503 gemini_unavailable (never fabricates)
        always_fail = MagicMock()
        always_fail.models.generate_content.side_effect = RuntimeError("503 Service Unavailable")
        with TestClient(fastapi_app) as client:
            orig_combined = api_module._engine.combined_gemini_service
            api_module._engine.combined_gemini_service = GeminiCombinedColorService(
                client=always_fail, load_env_file=False, max_retries=1, backoff_seconds=0.01
            )
            try:
                r = client.post(
                    "/api/v1/analyze",
                    files={"image": ("valid.jpg", _encode_jpeg(self.normal_bgr), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 503, r.text)
                self.assertEqual(always_fail.models.generate_content.call_count, 2)
                j = r.json()
                self.assertFalse(j["success"])
                self.assertEqual(j["status"], "gemini_unavailable")
                self.assertIsNone(j["skin_tone"])
            finally:
                api_module._engine.combined_gemini_service = orig_combined

    def test_08_portable_yunet_resolution_for_cloud(self) -> None:
        from src.preprocessing.face_detector import FaceDetector

        detector = FaceDetector()
        self.assertTrue(detector._model_path.is_file())
        self.assertEqual(detector._model_path.name, "face_detection_yunet_2023mar.onnx")
        # Portable models/ copy should be preferred over .venv/cache/
        self.assertEqual(detector._model_path.parent.name, "models")


if __name__ == "__main__":
    unittest.main(verbosity=2)
