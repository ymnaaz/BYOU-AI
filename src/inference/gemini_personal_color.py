"""Google Gemini Personal Color Analysis Service (`src/inference/gemini_personal_color.py`).

Uses the official `google-genai` SDK for 4-season Personal Color classification
(`Spring`, `Summer`, `Autumn`, `Winter`, or `Uncertain`) on face images that have
ALREADY passed the BYOU-AI Quality Gate.

Reuses shared security, image encoding, error classification, and response extraction
utilities from `gemini_undertone.py` without duplicating API key management or SDK logic.

Governance guarantees:
- Evaluates undertone cues, value (light-deep), chroma (muted-clear), contrast, and overall
  facial color harmony — NEVER decides season purely from skin lightness, hair color,
  hijab color, or clothing.
- Never fabricates numeric probability confidence; returns qualitative `confidence_level`
  (`low | medium | high`) and `confidence: None` for full Flutter numeric-field compatibility.
- Single request per analysis (zero automatic retry loops).
- Never logs API keys, `.env` contents, or user face images.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None

from ..project_paths import PROJECT_ROOT
from .gemini_undertone import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TIMEOUT_SEC,
    GeminiUndertoneService,
    _GeminiUndertoneSchema,
    _classify_gemini_exception,
    _extract_response_text,
    _prepare_face_jpeg_bytes,
    _sanitize_error_message,
)

logger = logging.getLogger("byou_ai.gemini_personal_color")

SEASON_CANONICAL_MAP: dict[str, str] = {
    "spring": "Spring",
    "summer": "Summer",
    "autumn": "Autumn",
    "winter": "Winter",
    "uncertain": "Uncertain",
}
SKINTONE_CANONICAL_MAP: dict[str, str] = {
    "light": "Light",
    "medium": "Medium",
    "deep": "Deep",
    "uncertain": "Uncertain",
}
RETRYABLE_GEMINI_ERROR_CODES = frozenset({"service_unavailable", "rate_limited"})
DEFAULT_GEMINI_MAX_RETRIES = 2
DEFAULT_GEMINI_BACKOFF_SEC = 0.5
ALLOWED_CONFIDENCES = frozenset({"low", "medium", "high"})
ALLOWED_VALUES = frozenset({"light", "medium", "deep", "uncertain"})
ALLOWED_CHROMAS = frozenset({"muted", "medium", "clear", "uncertain"})
ALLOWED_CONTRASTS = frozenset({"low", "medium", "high", "uncertain"})

PERSONAL_COLOR_SYSTEM_PROMPT = """Kamu adalah asisten analisis visual Personal Color (4 musim) untuk aplikasi kecantikan BYOU.
Tugasmu menilai kategori Personal Color dari foto wajah: Spring, Summer, Autumn, Winter, atau Uncertain.

FAKTOR ANALISIS WAJIB (evaluasi secara menyeluruh, bukan satu faktor saja):
1. Undertone kulit wajah (kecenderungan warm/golden/peach vs cool/pink/rosy vs neutral).
2. Value / tingkat kecerahan keseluruhan wajah (light, medium, deep).
3. Chroma / kejernihan warna alami wajah (muted/soft vs clear/bright).
4. Contrast / tingkat kontras alami antara kulit wajah, mata, alis, dan fitur wajah.

ATURAN KETAT YANG WAJIB DIPATUHI:
1. JANGAN menentukan musim hanya berdasarkan warna kulit terang atau gelap.
2. JANGAN menganggap rambut hitam/gelap atau hijab gelap otomatis berarti Autumn atau Winter. Pengguna Asia/Indonesia berambut gelap atau berhijab tetap bisa termasuk Spring, Summer, Autumn, maupun Winter.
3. JANGAN menggunakan warna pakaian, warna hijab, warna latar belakang, atau makeup tebal sebagai penentu musim. Fokus hanya pada warna kulit wajah, mata, dan alis alami.
4. Ringkasan 4 musim:
   - Spring: cenderung hangat (warm), cerah/jernih (clear/bright), ringan–sedang.
   - Summer: cenderung sejuk (cool), lembut/terredam (muted/soft), kontras rendah–sedang.
   - Autumn: cenderung hangat (warm), lembut/earthy (muted/rich), kedalaman sedang–dalam.
   - Winter: cenderung sejuk (cool), jernih/tegas (clear/vivid), kontras sedang–tinggi.
5. Jika pencahayaan tidak netral, foto kurang mendukung, makeup terlalu menutupi kulit, atau bukti visual tidak cukup untuk memilih musim secara bertanggung jawab, WAJIB kembalikan "Uncertain". Jangan memaksakan pilihan.
6. JANGAN mengarang ciri visual yang tidak terlihat pada foto dan JANGAN menyatakan hasil sebagai diagnosis ilmiah mutlak.
7. Tulis `explanation` dan `recommendation` singkat, jelas, dan sopan dalam Bahasa Indonesia.
8. Kembalikan HANYA objek JSON valid sesuai skema yang diminta."""


class _GeminiPersonalColorSchema(BaseModel):
    """Strict structured-output schema without default values for Gemini REST API compatibility."""

    season: Literal["Spring", "Summer", "Autumn", "Winter", "Uncertain"] = Field(
        description="Salah satu dari: Spring, Summer, Autumn, Winter, Uncertain"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="Tingkat keyakinan kualitatif internal model: low, medium, high"
    )
    value: Literal["light", "medium", "deep", "uncertain"] = Field(
        description="Penilaian tingkat kecerahan wajah: light, medium, deep, uncertain"
    )
    chroma: Literal["muted", "medium", "clear", "uncertain"] = Field(
        description="Penilaian kejernihan warna wajah: muted, medium, clear, uncertain"
    )
    contrast: Literal["low", "medium", "high", "uncertain"] = Field(
        description="Penilaian kontras alami fitur wajah: low, medium, high, uncertain"
    )
    explanation: str = Field(
        description="Penjelasan singkat bukti visual dalam Bahasa Indonesia"
    )
    quality_concern: list[str] = Field(
        description="Daftar kekhawatiran kualitas visual jika ada, atau list kosong []"
    )
    recommendation: str = Field(
        description="Saran singkat dalam Bahasa Indonesia jika diperlukan, atau string kosong"
    )


class GeminiPersonalColorService:
    """Service khusus inferensi Personal Color (4 musim) menggunakan Google Gemini Vision API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
        load_env_file: bool = True,
    ) -> None:
        if load_env_file and load_dotenv is not None:
            env_path = PROJECT_ROOT / ".env"
            if env_path.is_file():
                load_dotenv(dotenv_path=env_path, override=False)

        self._api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.model_name = (
            model_name
            if model_name is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip() or DEFAULT_GEMINI_MODEL

        raw_timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_GEMINI_TIMEOUT_SEC))
        try:
            env_timeout = float(raw_timeout)
        except ValueError:
            env_timeout = DEFAULT_GEMINI_TIMEOUT_SEC
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else env_timeout
        )
        self._client = client

    @property
    def is_configured(self) -> bool:
        return bool(self._client is not None or self._api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            return None
        if genai is None:
            raise RuntimeError("Paket google-genai belum terinstal di environment backend.")
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _unavailable_response(
        self,
        error_code: str,
        explanation: str,
        recommendation: str = "",
        latency_ms: int | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "label": None,
            "confidence": None,
            "confidence_level": None,
            "probabilities": None,
            "attributes": None,
            "explanation": explanation,
            "quality_concern": [],
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "model_id": f"gemini:{self.model_name}",
            "error_code": error_code,
            "latency_ms": latency_ms,
        }

    def _parse_and_validate_response(
        self, raw_text: str, latency_ms: int
    ) -> dict[str, Any]:
        if not raw_text or not isinstance(raw_text, str):
            return self._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Personal Color sementara tidak tersedia karena respons layanan AI kosong.",
                latency_ms=latency_ms,
            )

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except Exception:
            return self._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Personal Color sementara tidak tersedia karena format respons AI tidak valid.",
                latency_ms=latency_ms,
            )

        if not isinstance(data, dict):
            return self._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Personal Color sementara tidak tersedia karena struktur respons AI tidak sesuai.",
                latency_ms=latency_ms,
            )

        raw_season = str(data.get("season", "")).strip().lower()
        raw_conf = str(data.get("confidence", "")).strip().lower()
        if raw_season not in SEASON_CANONICAL_MAP:
            return self._unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Personal Color sementara tidak tersedia karena kategori musim tidak valid.",
                latency_ms=latency_ms,
            )
        if raw_conf not in ALLOWED_CONFIDENCES:
            return self._unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Personal Color sementara tidak tersedia karena tingkat keyakinan hasil tidak valid.",
                latency_ms=latency_ms,
            )

        canonical_season = SEASON_CANONICAL_MAP[raw_season]
        val_attr = str(data.get("value", "uncertain")).strip().lower()
        chr_attr = str(data.get("chroma", "uncertain")).strip().lower()
        con_attr = str(data.get("contrast", "uncertain")).strip().lower()
        if val_attr not in ALLOWED_VALUES:
            val_attr = "uncertain"
        if chr_attr not in ALLOWED_CHROMAS:
            chr_attr = "uncertain"
        if con_attr not in ALLOWED_CONTRASTS:
            con_attr = "uncertain"

        explanation = str(data.get("explanation", "")).strip()
        if not explanation:
            explanation = (
                "Bukti visual dari foto belum cukup kuat untuk menentukan Personal Color secara meyakinkan."
                if canonical_season == "Uncertain"
                else f"Estimasi visual menunjukkan kecenderungan Personal Color {canonical_season}."
            )

        raw_concerns = data.get("quality_concern", [])
        concerns = (
            [str(c).strip() for c in raw_concerns if str(c).strip()]
            if isinstance(raw_concerns, list)
            else []
        )
        recommendation = str(data.get("recommendation", "")).strip()

        status = "uncertain" if canonical_season == "Uncertain" else "completed"
        return {
            "status": status,
            "label": canonical_season,
            # Do NOT fabricate numeric probabilities from qualitative Gemini judgment
            "confidence": None,
            "confidence_level": raw_conf,
            "probabilities": None,
            "attributes": {
                "value": val_attr,
                "chroma": chr_attr,
                "contrast": con_attr,
            },
            "explanation": explanation,
            "quality_concern": concerns,
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "model_id": f"gemini:{self.model_name}",
            "error_code": None,
            "latency_ms": latency_ms,
        }

    def _call_gemini_once(self, client: Any, jpeg_bytes: bytes) -> str:
        """Execute a single Gemini multimodal request for Personal Color (no retries)."""
        user_prompt = (
            "Analisis Personal Color (Spring, Summer, Autumn, Winter, atau Uncertain) dari foto wajah ini "
            "dengan mempertimbangkan undertone, value, chroma, dan contrast secara menyeluruh. "
            "Abaikan warna hijab, pakaian, rambut yang tidak menentukan musim secara otomatis, dan latar belakang. "
            "Kembalikan JSON sesuai skema: season, confidence, value, chroma, contrast, explanation, quality_concern, recommendation."
        )

        if genai_types is not None:
            image_part = genai_types.Part.from_bytes(
                data=jpeg_bytes, mime_type="image/jpeg"
            )
            config = genai_types.GenerateContentConfig(
                system_instruction=PERSONAL_COLOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=_GeminiPersonalColorSchema,
                temperature=0.1,
            )
            contents: list[Any] = [user_prompt, image_part]
        else:  # pragma: no cover
            import base64

            contents = [
                PERSONAL_COLOR_SYSTEM_PROMPT + "\n\n" + user_prompt,
                {
                    "inline_data": {
                        "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                        "mime_type": "image/jpeg",
                    }
                },
            ]
            config = {"response_mime_type": "application/json", "temperature": 0.1}

        response = client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        return _extract_response_text(response)

    def analyze_face_bgr(self, face_bgr: np.ndarray) -> dict[str, Any]:
        """Analyze Personal Color from a Quality-Gate-approved BGR face image."""
        if not self.is_configured:
            return self._unavailable_response(
                error_code="api_key_missing",
                explanation="Analisis Personal Color sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                recommendation="Hubungi pengelola aplikasi untuk mengaktifkan konfigurasi layanan Personal Color.",
            )

        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0:
            return self._unavailable_response(
                error_code="invalid_image",
                explanation="Analisis Personal Color tidak dapat dijalankan karena gambar wajah tidak valid.",
            )

        try:
            client = self._get_client()
        except Exception:
            return self._unavailable_response(
                error_code="sdk_unavailable",
                explanation="Analisis Personal Color sementara tidak tersedia karena library layanan AI belum siap.",
            )

        if client is None:
            return self._unavailable_response(
                error_code="api_key_missing",
                explanation="Analisis Personal Color sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
            )

        try:
            jpeg_bytes = _prepare_face_jpeg_bytes(face_bgr)
        except Exception:
            return self._unavailable_response(
                error_code="image_encode_failed",
                explanation="Analisis Personal Color tidak dapat dijalankan karena gambar gagal diproses.",
            )

        t0 = time.perf_counter()
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._call_gemini_once, client, jpeg_bytes)
        try:
            raw_text = future.result(timeout=self.timeout_seconds)
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            logger.info(
                "Gemini personal_color request completed model=%s latency_ms=%d",
                self.model_name,
                latency_ms,
            )
            return self._parse_and_validate_response(raw_text, latency_ms=latency_ms)
        except (FuturesTimeoutError, TimeoutError):
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            logger.warning(
                "Gemini personal_color request timed out model=%s latency_ms=%d",
                self.model_name,
                latency_ms,
            )
            return self._unavailable_response(
                error_code="timeout",
                explanation="Analisis Personal Color melebihi batas waktu. Hasil analisis lain tetap tersedia.",
                recommendation="Coba lakukan analisis ulang beberapa saat lagi.",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            error_code, _ut_expl, http_code, api_status = _classify_gemini_exception(exc)
            safe_detail = _sanitize_error_message(
                str(getattr(exc, "message", None) or exc),
                api_key=self._api_key,
            )
            logger.warning(
                "Gemini personal_color request failed model=%s error_code=%s exc_type=%s http_code=%s api_status=%s latency_ms=%d detail=%s",
                self.model_name,
                error_code,
                type(exc).__name__,
                http_code,
                api_status,
                latency_ms,
                safe_detail,
            )
            pc_expl_map = {
                "rate_limited": "Analisis Personal Color sementara mencapai batas kuota layanan.",
                "auth_error": "Analisis Personal Color sementara tidak tersedia karena kendala autentikasi layanan AI.",
                "model_not_found": "Analisis Personal Color sementara tidak tersedia karena konfigurasi model AI tidak ditemukan.",
                "invalid_request": "Analisis Personal Color sementara tidak tersedia karena format permintaan ditolak.",
                "service_unavailable": "Layanan analisis Personal Color eksternal sedang mengalami gangguan sementara.",
                "timeout": "Analisis Personal Color melebihi batas waktu.",
            }
            explanation = pc_expl_map.get(
                error_code,
                "Analisis Personal Color sementara tidak tersedia karena gangguan layanan eksternal.",
            )
            return self._unavailable_response(
                error_code=error_code,
                explanation=explanation,
                recommendation="Silakan coba lagi nanti jika ingin melihat analisis Personal Color.",
                latency_ms=latency_ms,
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)


COMBINED_COLOR_SYSTEM_PROMPT = """Kamu adalah asisten analisis visual warna wajah untuk aplikasi kecantikan BYOU.
Dalam satu permintaan terstruktur ini, lakukan TIGA penilaian visual terpisah dan independen dari foto wajah:
(A) `skin_tone`: Light, Medium, Deep, atau Uncertain.
(B) `undertone`: warm, cool, neutral, atau uncertain.
(C) `personal_color`: Spring, Summer, Autumn, Winter, atau Uncertain (beserta atribut value, chroma, contrast).

ATURAN KETAT UNTUK SKIN TONE:
1. Evaluasi HANYA warna kulit alami pada area wajah (pipi, dahi, rahang). Abaikan warna rambut, hijab, pakaian, latar belakang, aksesori, atau makeup.
2. Gunakan HANYA label standar: "Light", "Medium", "Deep", atau "Uncertain". JANGAN pernah menggunakan label "Dark" (gunakan "Deep" secara konsisten).
3. Pertimbangkan efek pencahayaan: kulit Deep yang terkena cahaya terang tetap Deep (jangan keliru menganggapnya Medium hanya karena fotonya terang).
4. Jika bukti visual tidak cukup untuk menentukan Skin Tone secara bertanggung jawab, WAJIB kembalikan "Uncertain".

ATURAN KETAT UNTUK UNDERTONE:
1. Evaluasi HANYA warna kulit wajah alami (golden/yellow/peach = warm; pink/rosy/bluish = cool; seimbang = neutral).
2. JANGAN menentukan undertone hanya dari kulit terang/gelap. Kulit Deep tidak otomatis warm dan kulit Light tidak otomatis cool.
3. JANGAN menggunakan warna hijab, rambut, pakaian, latar belakang, atau makeup sebagai penentu undertone.
4. Jika pencahayaan tidak netral atau bukti visual tidak cukup, WAJIB kembalikan "uncertain".

ATURAN KETAT UNTUK PERSONAL COLOR (4 MUSIM):
1. Evaluasi secara menyeluruh: undertone kulit wajah, value (light/medium/deep), chroma (muted/medium/clear), dan contrast (low/medium/high).
2. JANGAN menentukan musim hanya dari Skin Tone, label Undertone saja, atau warna rambut/hijab gelap. Pengguna Asia/Indonesia berambut gelap atau berhijab tetap bisa termasuk Spring, Summer, Autumn, maupun Winter.
3. JANGAN menggunakan warna hijab, pakaian, latar belakang, atau makeup tebal sebagai penentu musim.
4. Ringkasan 4 musim:
   - Spring: hangat (warm), cerah/jernih (clear/bright), ringan–sedang.
   - Summer: sejuk (cool), lembut/terredam (muted/soft), kontras rendah–sedang.
   - Autumn: hangat (warm), lembut/earthy (muted/rich), kedalaman sedang–dalam.
   - Winter: sejuk (cool), jernih/tegas (clear/vivid), kontras sedang–tinggi.
5. Jika bukti visual tidak cukup, WAJIB kembalikan "Uncertain".

ATURAN UMUM:
- JANGAN mengarang ciri visual yang tidak terlihat dan JANGAN menyatakan hasil sebagai diagnosis ilmiah mutlak.
- Tulis `explanation` dan `recommendation` singkat, sopan, dan jelas dalam Bahasa Indonesia untuk masing-masing bagian.
- Kembalikan HANYA objek JSON valid sesuai skema yang diminta."""


class _GeminiSkinToneSchema(BaseModel):
    """Strict structured-output schema for Skin Tone without default values."""

    skin_tone: Literal["Light", "Medium", "Deep", "Uncertain"] = Field(
        description="Salah satu dari: Light, Medium, Deep, Uncertain (jangan gunakan Dark)"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="Tingkat keyakinan kualitatif internal model: low, medium, high"
    )
    explanation: str = Field(
        description="Penjelasan singkat warna kulit wajah dalam Bahasa Indonesia"
    )
    quality_concern: list[str] = Field(
        description="Daftar kekhawatiran kualitas visual jika ada, atau list kosong []"
    )
    recommendation: str = Field(
        description="Saran singkat dalam Bahasa Indonesia jika diperlukan, atau string kosong"
    )


class _GeminiCombinedColorSchema(BaseModel):
    """Combined structured-output schema for single-request Skin Tone + Undertone + Personal Color."""

    skin_tone: _GeminiSkinToneSchema = Field(
        description="Hasil analisis Skin Tone (Light, Medium, Deep, Uncertain) secara independen"
    )
    undertone: _GeminiUndertoneSchema = Field(
        description="Hasil analisis Undertone kulit wajah secara independen"
    )
    personal_color: _GeminiPersonalColorSchema = Field(
        description="Hasil analisis Personal Color 4 musim secara menyeluruh"
    )


class GeminiCombinedColorService:
    """Single-request Gemini Vision service returning independently validated
    `(skin_tone, undertone, personal_color)` with limited exponential-backoff retry.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
        load_env_file: bool = True,
        max_retries: int = DEFAULT_GEMINI_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_GEMINI_BACKOFF_SEC,
    ) -> None:
        self._undertone_helper = GeminiUndertoneService(
            api_key=api_key,
            model_name=model_name,
            timeout_seconds=timeout_seconds,
            client=client,
            load_env_file=load_env_file,
        )
        self._pc_helper = GeminiPersonalColorService(
            api_key=api_key,
            model_name=model_name,
            timeout_seconds=timeout_seconds,
            client=client,
            load_env_file=load_env_file,
        )
        self._api_key = self._pc_helper._api_key
        self.model_name = self._pc_helper.model_name
        self.timeout_seconds = self._pc_helper.timeout_seconds
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = max(0.0, float(backoff_seconds))
        self._client = client

    @property
    def is_configured(self) -> bool:
        return bool(self._client is not None or self._api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            return None
        if genai is None:
            raise RuntimeError("Paket google-genai belum terinstal di environment backend.")
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _skintone_unavailable_response(
        self,
        error_code: str,
        explanation: str,
        recommendation: str = "",
        latency_ms: int | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "label": None,
            "confidence": None,
            "confidence_level": None,
            "probabilities": None,
            "explanation": explanation,
            "quality_concern": [],
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "model_id": f"gemini:{self.model_name}",
            "error_code": error_code,
            "latency_ms": latency_ms,
        }

    def _parse_and_validate_skintone(
        self, sub_data: Any, latency_ms: int
    ) -> dict[str, Any]:
        if not isinstance(sub_data, dict):
            return self._skintone_unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Skin Tone sementara tidak tersedia karena bagian skin_tone tidak ditemukan.",
                latency_ms=latency_ms,
            )

        raw_st = str(sub_data.get("skin_tone", "")).strip().lower()
        raw_conf = str(sub_data.get("confidence", "")).strip().lower()
        if raw_st not in SKINTONE_CANONICAL_MAP:
            return self._skintone_unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Skin Tone sementara tidak tersedia karena kategori Skin Tone tidak valid.",
                latency_ms=latency_ms,
            )
        if raw_conf not in ALLOWED_CONFIDENCES:
            return self._skintone_unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Skin Tone sementara tidak tersedia karena tingkat keyakinan hasil tidak valid.",
                latency_ms=latency_ms,
            )

        canonical_st = SKINTONE_CANONICAL_MAP[raw_st]
        explanation = str(sub_data.get("explanation", "")).strip()
        if not explanation:
            explanation = (
                "Bukti visual dari foto belum cukup kuat untuk menentukan Skin Tone secara meyakinkan."
                if canonical_st == "Uncertain"
                else f"Estimasi visual menunjukkan kategori Skin Tone {canonical_st}."
            )

        raw_concerns = sub_data.get("quality_concern", [])
        concerns = (
            [str(c).strip() for c in raw_concerns if str(c).strip()]
            if isinstance(raw_concerns, list)
            else []
        )
        recommendation = str(sub_data.get("recommendation", "")).strip()
        status = "uncertain" if canonical_st == "Uncertain" else "completed"

        return {
            "status": status,
            "label": canonical_st,
            "confidence": None,
            "confidence_level": raw_conf,
            "probabilities": None,
            "explanation": explanation,
            "quality_concern": concerns,
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "model_id": f"gemini:{self.model_name}",
            "error_code": None,
            "latency_ms": latency_ms,
        }

    def _all_unavailable(
        self,
        error_code: str,
        st_expl: str,
        ut_expl: str,
        pc_expl: str,
        recommendation: str = "",
        latency_ms: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        return (
            self._skintone_unavailable_response(
                error_code=error_code,
                explanation=st_expl,
                recommendation=recommendation,
                latency_ms=latency_ms,
            ),
            self._undertone_helper._unavailable_response(
                error_code=error_code,
                explanation=ut_expl,
                recommendation=recommendation,
                latency_ms=latency_ms,
            ),
            self._pc_helper._unavailable_response(
                error_code=error_code,
                explanation=pc_expl,
                recommendation=recommendation,
                latency_ms=latency_ms,
            ),
        )

    def _parse_and_validate_combined(
        self, raw_text: str, latency_ms: int
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        if not raw_text or not isinstance(raw_text, str):
            return self._all_unavailable(
                error_code="invalid_json",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena respons layanan AI kosong.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena respons layanan AI kosong.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena respons layanan AI kosong.",
                latency_ms=latency_ms,
            )

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except Exception:
            return self._all_unavailable(
                error_code="invalid_json",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena format respons AI tidak valid.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena format respons AI tidak valid.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena format respons AI tidak valid.",
                latency_ms=latency_ms,
            )

        if not isinstance(data, dict):
            return self._all_unavailable(
                error_code="invalid_json",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena struktur respons AI tidak sesuai.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena struktur respons AI tidak sesuai.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena struktur respons AI tidak sesuai.",
                latency_ms=latency_ms,
            )

        st_sub = data.get("skin_tone")
        ut_sub = data.get("undertone")
        pc_sub = data.get("personal_color")

        st_res = self._parse_and_validate_skintone(st_sub, latency_ms=latency_ms)
        ut_res = (
            self._undertone_helper._parse_and_validate_response(
                json.dumps(ut_sub, ensure_ascii=False), latency_ms=latency_ms
            )
            if isinstance(ut_sub, dict)
            else self._undertone_helper._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Undertone sementara tidak tersedia karena bagian undertone tidak ditemukan.",
                latency_ms=latency_ms,
            )
        )
        pc_res = (
            self._pc_helper._parse_and_validate_response(
                json.dumps(pc_sub, ensure_ascii=False), latency_ms=latency_ms
            )
            if isinstance(pc_sub, dict)
            else self._pc_helper._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Personal Color sementara tidak tersedia karena bagian personal_color tidak ditemukan.",
                latency_ms=latency_ms,
            )
        )
        return st_res, ut_res, pc_res

    def _call_gemini_once(self, client: Any, jpeg_bytes: bytes) -> str:
        user_prompt = (
            "Analisis foto wajah ini untuk menghasilkan tiga objek terpisah dalam satu JSON: "
            "1) `skin_tone` (Light, Medium, Deep, atau Uncertain — jangan gunakan Dark), "
            "2) `undertone` (warm, cool, neutral, atau uncertain), dan "
            "3) `personal_color` (Spring, Summer, Autumn, Winter, atau Uncertain beserta value, chroma, contrast). "
            "Evaluasi masing-masing secara independen berdasarkan kulit wajah, mata, dan alis alami. "
            "Abaikan warna hijab, pakaian, rambut gelap, dan latar belakang."
        )

        if genai_types is not None:
            image_part = genai_types.Part.from_bytes(
                data=jpeg_bytes, mime_type="image/jpeg"
            )
            config = genai_types.GenerateContentConfig(
                system_instruction=COMBINED_COLOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=_GeminiCombinedColorSchema,
                temperature=0.1,
            )
            contents: list[Any] = [user_prompt, image_part]
        else:  # pragma: no cover
            import base64

            contents = [
                COMBINED_COLOR_SYSTEM_PROMPT + "\n\n" + user_prompt,
                {
                    "inline_data": {
                        "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                        "mime_type": "image/jpeg",
                    }
                },
            ]
            config = {"response_mime_type": "application/json", "temperature": 0.1}

        response = client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        return _extract_response_text(response)

    def analyze_face_bgr(
        self, face_bgr: np.ndarray
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Analyze Skin Tone, Undertone, and Personal Color in 1 Gemini Vision request
        with limited exponential-backoff retry for transient errors (429 / 503)."""
        if not self.is_configured:
            return self._all_unavailable(
                error_code="api_key_missing",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                recommendation="Hubungi pengelola aplikasi untuk mengaktifkan konfigurasi layanan AI.",
            )

        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0:
            return self._all_unavailable(
                error_code="invalid_image",
                st_expl="Analisis Skin Tone tidak dapat dijalankan karena gambar wajah tidak valid.",
                ut_expl="Analisis Undertone tidak dapat dijalankan karena gambar wajah tidak valid.",
                pc_expl="Analisis Personal Color tidak dapat dijalankan karena gambar wajah tidak valid.",
            )

        try:
            client = self._get_client()
        except Exception:
            return self._all_unavailable(
                error_code="sdk_unavailable",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena library layanan AI belum siap.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena library layanan AI belum siap.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena library layanan AI belum siap.",
            )

        if client is None:
            return self._all_unavailable(
                error_code="api_key_missing",
                st_expl="Analisis Skin Tone sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                ut_expl="Analisis Undertone sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
                pc_expl="Analisis Personal Color sementara tidak tersedia karena layanan AI belum dikonfigurasi.",
            )

        try:
            jpeg_bytes = _prepare_face_jpeg_bytes(face_bgr)
        except Exception:
            return self._all_unavailable(
                error_code="image_encode_failed",
                st_expl="Analisis Skin Tone tidak dapat dijalankan karena gambar gagal diproses.",
                ut_expl="Analisis Undertone tidak dapat dijalankan karena gambar gagal diproses.",
                pc_expl="Analisis Personal Color tidak dapat dijalankan karena gambar gagal diproses.",
            )

        t0 = time.perf_counter()
        attempts = self.max_retries + 1
        last_error_code = "api_error"
        last_ut_expl = "Analisis Undertone sementara tidak tersedia karena gangguan layanan eksternal."

        for attempt in range(attempts):
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(self._call_gemini_once, client, jpeg_bytes)
            try:
                raw_text = future.result(timeout=self.timeout_seconds)
                latency_ms = int(round((time.perf_counter() - t0) * 1000))
                logger.info(
                    "Gemini combined (skin_tone+undertone+personal_color) completed model=%s attempt=%d latency_ms=%d",
                    self.model_name,
                    attempt + 1,
                    latency_ms,
                )
                return self._parse_and_validate_combined(raw_text, latency_ms=latency_ms)
            except (FuturesTimeoutError, TimeoutError):
                latency_ms = int(round((time.perf_counter() - t0) * 1000))
                logger.warning(
                    "Gemini combined request timed out model=%s attempt=%d latency_ms=%d",
                    self.model_name,
                    attempt + 1,
                    latency_ms,
                )
                return self._all_unavailable(
                    error_code="timeout",
                    st_expl="Analisis Skin Tone melebihi batas waktu.",
                    ut_expl="Analisis Undertone melebihi batas waktu.",
                    pc_expl="Analisis Personal Color melebihi batas waktu.",
                    recommendation="Coba lakukan analisis ulang beberapa saat lagi.",
                    latency_ms=latency_ms,
                )
            except Exception as exc:
                latency_ms = int(round((time.perf_counter() - t0) * 1000))
                error_code, ut_expl, http_code, api_status = _classify_gemini_exception(exc)
                last_error_code = error_code
                last_ut_expl = ut_expl
                safe_detail = _sanitize_error_message(
                    str(getattr(exc, "message", None) or exc),
                    api_key=self._api_key,
                )
                logger.warning(
                    "Gemini combined request failed model=%s attempt=%d/%d error_code=%s exc_type=%s http_code=%s api_status=%s latency_ms=%d detail=%s",
                    self.model_name,
                    attempt + 1,
                    attempts,
                    error_code,
                    type(exc).__name__,
                    http_code,
                    api_status,
                    latency_ms,
                    safe_detail,
                )
                if (
                    error_code in RETRYABLE_GEMINI_ERROR_CODES
                    and attempt < self.max_retries
                ):
                    delay = self.backoff_seconds * (2 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                break
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        st_expl_map = {
            "rate_limited": "Analisis Skin Tone sementara mencapai batas kuota layanan.",
            "auth_error": "Analisis Skin Tone sementara tidak tersedia karena kendala autentikasi layanan AI.",
            "model_not_found": "Analisis Skin Tone sementara tidak tersedia karena konfigurasi model AI tidak ditemukan.",
            "invalid_request": "Analisis Skin Tone sementara tidak tersedia karena format permintaan ditolak.",
            "service_unavailable": "Layanan analisis Skin Tone eksternal sedang mengalami gangguan sementara.",
            "timeout": "Analisis Skin Tone melebihi batas waktu.",
        }
        pc_expl_map = {
            "rate_limited": "Analisis Personal Color sementara mencapai batas kuota layanan.",
            "auth_error": "Analisis Personal Color sementara tidak tersedia karena kendala autentikasi layanan AI.",
            "model_not_found": "Analisis Personal Color sementara tidak tersedia karena konfigurasi model AI tidak ditemukan.",
            "invalid_request": "Analisis Personal Color sementara tidak tersedia karena format permintaan ditolak.",
            "service_unavailable": "Layanan analisis Personal Color eksternal sedang mengalami gangguan sementara.",
            "timeout": "Analisis Personal Color melebihi batas waktu.",
        }
        return self._all_unavailable(
            error_code=last_error_code,
            st_expl=st_expl_map.get(
                last_error_code,
                "Analisis Skin Tone sementara tidak tersedia karena gangguan layanan eksternal.",
            ),
            ut_expl=last_ut_expl,
            pc_expl=pc_expl_map.get(
                last_error_code,
                "Analisis Personal Color sementara tidak tersedia karena gangguan layanan eksternal.",
            ),
            recommendation="Silakan coba lagi beberapa saat lagi.",
            latency_ms=latency_ms,
        )
