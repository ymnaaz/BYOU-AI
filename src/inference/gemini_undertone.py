"""Google Gemini Undertone Analysis Service (`src/inference/gemini_undertone.py`).

Uses the official `google-genai` SDK exclusively for Undertone classification
(`warm`, `cool`, `neutral`, `uncertain`) on face images that have ALREADY passed
the local BYOU-AI Quality Gate.

Security & governance guarantees:
- Reads `GEMINI_API_KEY` and `GEMINI_MODEL` only from backend environment / `.env`.
- Never logs API keys, credentials, or raw user face data.
- Single request per analysis (zero automatic retry loops to control API cost).
- Strict backend JSON & enum validation (never trusts raw LLM output).
- Never fabricates a fallback Undertone label when Gemini fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Literal

import cv2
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

logger = logging.getLogger("byou_ai.gemini_undertone")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_SEC = 20.0
MAX_GEMINI_IMAGE_SIDE = 512

ALLOWED_UNDERTONES = frozenset({"warm", "cool", "neutral", "uncertain"})
ALLOWED_CONFIDENCES = frozenset({"low", "medium", "high"})

UNDERTONE_SYSTEM_PROMPT = """Kamu adalah asisten analisis visual warna kulit untuk aplikasi kecantikan BYOU.
Tugasmu HANYA menilai kecenderungan undertone kulit wajah: warm, cool, neutral, atau uncertain.

ATURAN KETAT YANG WAJIB DIPATUHI:
1. Analisis HANYA warna kulit alami pada area wajah (pipi, dahi, rahang). Abaikan warna hijab, rambut, pakaian, latar belakang, aksesori, atau makeup (lipstik, blush, eyeshadow).
2. JANGAN menentukan undertone hanya dari tingkat kecerahan kulit (terang atau gelap).
3. JANGAN menganggap kulit gelap otomatis warm atau kulit terang otomatis cool. Semua tingkat skin tone (Light, Medium, Deep) dapat memiliki undertone warm, cool, maupun neutral.
4. Definisi visual umum:
   - warm: kulit wajah cenderung bernuansa golden, kuning, atau peach.
   - cool: kulit wajah cenderung bernuansa pink, rosy, atau sedikit kebiruan.
   - neutral: tidak ada kecenderungan warm atau cool yang cukup dominan (seimbang).
   - uncertain: bukti visual tidak cukup untuk membuat keputusan yang dapat dipertanggungjawabkan.
5. Jika pencahayaan tampak tidak netral, terdapat color cast kuat, wajah tertutup sebagian, makeup terlalu tebal menutupi kulit, atau bukti visual tidak cukup, WAJIB kembalikan "uncertain". Jangan memaksa memilih warm/cool/neutral.
6. JANGAN mengarang ciri visual yang tidak terlihat pada foto (misalnya pembuluh darah pergelangan tangan).
7. JANGAN menyatakan hasil sebagai diagnosis medis atau kepastian ilmiah mutlak; ini adalah estimasi visual awal dari satu foto.
8. Tulis `explanation` dan `recommendation` secara singkat, sopan, dan mudah dipahami dalam Bahasa Indonesia.
9. Kembalikan HANYA objek JSON valid sesuai skema yang diminta."""


class _GeminiUndertoneSchema(BaseModel):
    """Strict structured-output schema without default values (Gemini REST API rejects `default` in response_schema)."""

    undertone: Literal["warm", "cool", "neutral", "uncertain"] = Field(
        description="Salah satu dari: warm, cool, neutral, uncertain"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="Salah satu dari: low, medium, high"
    )
    explanation: str = Field(
        description="Penjelasan singkat bukti visual kulit wajah dalam Bahasa Indonesia"
    )
    quality_concern: list[str] = Field(
        description="Daftar kekhawatiran kualitas visual jika ada, atau list kosong []"
    )
    recommendation: str = Field(
        description="Saran singkat dalam Bahasa Indonesia jika diperlukan, atau string kosong"
    )


_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{16,}")
_URL_KEY_PATTERN = re.compile(r"([?&]key=)[^&\s]+", flags=re.IGNORECASE)


def _sanitize_error_message(raw_message: str, api_key: str = "", max_len: int = 280) -> str:
    """Remove any potential API key or credential tokens before logging."""
    msg = (raw_message or "").replace("\r", " ").replace("\n", " ").strip()
    if api_key:
        msg = msg.replace(api_key, "[REDACTED]")
    msg = _API_KEY_PATTERN.sub("[REDACTED_KEY]", msg)
    msg = _URL_KEY_PATTERN.sub(r"\1[REDACTED]", msg)
    if len(msg) > max_len:
        msg = msg[:max_len] + "..."
    return msg


def _classify_gemini_exception(
    exc: Exception,
) -> tuple[str, str, int | None, str | None]:
    """Classify Gemini SDK / network exceptions into actionable error codes & safe user explanations."""
    raw_code = getattr(exc, "code", None)
    http_code: int | None = None
    if isinstance(raw_code, int):
        http_code = raw_code
    elif isinstance(raw_code, str) and raw_code.isdigit():
        http_code = int(raw_code)

    raw_status = getattr(exc, "status", None)
    api_status = str(raw_status).strip().upper() if raw_status else None

    err_text = f"{type(exc).__name__} {getattr(exc, 'message', '')} {exc}".lower()

    if isinstance(exc, (FuturesTimeoutError, TimeoutError)) or http_code == 504 or api_status == "DEADLINE_EXCEEDED" or "timed out" in err_text or "deadline_exceeded" in err_text:
        return (
            "timeout",
            "Analisis Undertone melebihi batas waktu. Hasil Skin Tone dan Personal Color tetap tersedia.",
            http_code,
            api_status,
        )

    if (
        http_code == 429
        or api_status == "RESOURCE_EXHAUSTED"
        or "429" in err_text
        or "resource_exhausted" in err_text
        or "quota" in err_text
        or "rate limit" in err_text
    ):
        return (
            "rate_limited",
            "Analisis Undertone sementara mencapai batas kuota layanan. Hasil Skin Tone dan Personal Color tetap tersedia.",
            http_code,
            api_status,
        )

    if (
        http_code in (401, 403)
        or api_status in ("UNAUTHENTICATED", "PERMISSION_DENIED")
        or "api key not valid" in err_text
        or "api_key_invalid" in err_text
        or "permission_denied" in err_text
        or "unauthenticated" in err_text
    ):
        return (
            "auth_error",
            "Analisis Undertone sementara tidak tersedia karena kendala autentikasi layanan AI.",
            http_code,
            api_status,
        )

    if (
        http_code == 404
        or api_status == "NOT_FOUND"
        or "not found" in err_text
        or "is not supported for generatecontent" in err_text
    ):
        return (
            "model_not_found",
            "Analisis Undertone sementara tidak tersedia karena konfigurasi model AI tidak ditemukan.",
            http_code,
            api_status,
        )

    if (
        http_code == 400
        or api_status in ("INVALID_ARGUMENT", "FAILED_PRECONDITION")
        or "invalid_argument" in err_text
        or "invalid json payload" in err_text
        or "bad request" in err_text
    ):
        return (
            "invalid_request",
            "Analisis Undertone sementara tidak tersedia karena format permintaan ke layanan AI ditolak.",
            http_code,
            api_status,
        )

    if (
        http_code in (500, 502, 503)
        or api_status in ("UNAVAILABLE", "INTERNAL")
        or "service unavailable" in err_text
    ):
        return (
            "service_unavailable",
            "Layanan analisis Undertone eksternal sedang mengalami gangguan sementara. Hasil Skin Tone dan Personal Color tetap tersedia.",
            http_code,
            api_status,
        )

    return (
        "api_error",
        "Analisis Undertone sementara tidak tersedia karena gangguan layanan eksternal.",
        http_code,
        api_status,
    )


def _extract_response_text(response: Any) -> str:
    """Safely extract text from a google-genai GenerateContentResponse."""
    try:
        txt = getattr(response, "text", None)
        if isinstance(txt, str) and txt.strip():
            return txt
    except Exception:
        pass

    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = [
            str(getattr(p, "text", ""))
            for p in parts
            if getattr(p, "text", None)
        ]
        joined = "".join(chunks).strip()
        if joined:
            return joined
    return ""


def _prepare_face_jpeg_bytes(face_bgr: np.ndarray, max_side: int = MAX_GEMINI_IMAGE_SIDE) -> bytes:
    """Resize face image to a compact JPEG (<= 512px) to minimize token cost and latency."""
    h, w = face_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(face_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = face_bgr

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Gagal mengonversi gambar wajah ke JPEG untuk analisis Undertone.")
    return buf.tobytes()


class GeminiUndertoneService:
    """Service khusus inferensi Undertone menggunakan Google Gemini API."""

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
            "explanation": explanation,
            "quality_concern": [],
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "error_code": error_code,
            "latency_ms": latency_ms,
        }

    def _parse_and_validate_response(
        self, raw_text: str, latency_ms: int
    ) -> dict[str, Any]:
        if not raw_text or not isinstance(raw_text, str):
            return self._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Undertone sementara tidak tersedia karena respons layanan AI kosong.",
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
                explanation="Analisis Undertone sementara tidak tersedia karena format respons AI tidak valid.",
                latency_ms=latency_ms,
            )

        if not isinstance(data, dict):
            return self._unavailable_response(
                error_code="invalid_json",
                explanation="Analisis Undertone sementara tidak tersedia karena struktur respons AI tidak sesuai.",
                latency_ms=latency_ms,
            )

        raw_ut = str(data.get("undertone", "")).strip().lower()
        raw_conf = str(data.get("confidence", "")).strip().lower()
        if raw_ut not in ALLOWED_UNDERTONES:
            return self._unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Undertone sementara tidak tersedia karena kategori hasil tidak valid.",
                latency_ms=latency_ms,
            )
        if raw_conf not in ALLOWED_CONFIDENCES:
            return self._unavailable_response(
                error_code="invalid_enum",
                explanation="Analisis Undertone sementara tidak tersedia karena tingkat keyakinan hasil tidak valid.",
                latency_ms=latency_ms,
            )

        explanation = str(data.get("explanation", "")).strip()
        if not explanation:
            explanation = (
                "Bukti visual dari foto belum cukup kuat untuk menentukan undertone secara meyakinkan."
                if raw_ut == "uncertain"
                else f"Estimasi visual menunjukkan kecenderungan undertone {raw_ut}."
            )

        raw_concerns = data.get("quality_concern", [])
        if isinstance(raw_concerns, list):
            concerns = [str(c).strip() for c in raw_concerns if str(c).strip()]
        else:
            concerns = []

        recommendation = str(data.get("recommendation", "")).strip()

        status = "uncertain" if raw_ut == "uncertain" else "completed"
        return {
            "status": status,
            "label": raw_ut,
            "confidence": raw_conf,
            "explanation": explanation,
            "quality_concern": concerns,
            "recommendation": recommendation,
            "provider": "gemini",
            "model": self.model_name,
            "error_code": None,
            "latency_ms": latency_ms,
        }

    def _call_gemini_once(self, client: Any, jpeg_bytes: bytes) -> str:
        """Execute a single Gemini multimodal request (no retries)."""
        user_prompt = (
            "Analisis undertone kulit wajah pada foto ini berdasarkan aturan yang diberikan "
            "dan kembalikan JSON dengan field: undertone, confidence, explanation, quality_concern, recommendation."
        )

        if genai_types is not None:
            image_part = genai_types.Part.from_bytes(
                data=jpeg_bytes, mime_type="image/jpeg"
            )
            config = genai_types.GenerateContentConfig(
                system_instruction=UNDERTONE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=_GeminiUndertoneSchema,
                temperature=0.1,
            )
            contents: list[Any] = [user_prompt, image_part]
        else:  # Fallback for mocked environments where google.genai is absent
            import base64

            contents = [
                UNDERTONE_SYSTEM_PROMPT + "\n\n" + user_prompt,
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
        """Analyze undertone from a Quality-Gate-approved BGR face image."""
        if not self.is_configured:
            return self._unavailable_response(
                error_code="api_key_missing",
                explanation="Analisis Undertone sementara tidak tersedia karena layanan AI Undertone belum dikonfigurasi.",
                recommendation="Hubungi pengelola aplikasi untuk mengaktifkan konfigurasi layanan Undertone.",
            )

        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0:
            return self._unavailable_response(
                error_code="invalid_image",
                explanation="Analisis Undertone tidak dapat dijalankan karena gambar wajah tidak valid.",
            )

        try:
            client = self._get_client()
        except Exception:
            return self._unavailable_response(
                error_code="sdk_unavailable",
                explanation="Analisis Undertone sementara tidak tersedia karena library layanan AI belum siap.",
            )

        if client is None:
            return self._unavailable_response(
                error_code="api_key_missing",
                explanation="Analisis Undertone sementara tidak tersedia karena layanan AI Undertone belum dikonfigurasi.",
            )

        try:
            jpeg_bytes = _prepare_face_jpeg_bytes(face_bgr)
        except Exception:
            return self._unavailable_response(
                error_code="image_encode_failed",
                explanation="Analisis Undertone tidak dapat dijalankan karena gambar gagal diproses.",
            )

        t0 = time.perf_counter()
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._call_gemini_once, client, jpeg_bytes)
        try:
            raw_text = future.result(timeout=self.timeout_seconds)
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            logger.info(
                "Gemini undertone request completed model=%s latency_ms=%d",
                self.model_name,
                latency_ms,
            )
            return self._parse_and_validate_response(raw_text, latency_ms=latency_ms)
        except (FuturesTimeoutError, TimeoutError):
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            logger.warning(
                "Gemini undertone request timed out model=%s latency_ms=%d",
                self.model_name,
                latency_ms,
            )
            return self._unavailable_response(
                error_code="timeout",
                explanation="Analisis Undertone melebihi batas waktu. Hasil Skin Tone dan Personal Color tetap tersedia.",
                recommendation="Coba lakukan analisis ulang beberapa saat lagi.",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            error_code, explanation, http_code, api_status = _classify_gemini_exception(exc)
            safe_detail = _sanitize_error_message(
                str(getattr(exc, "message", None) or exc),
                api_key=self._api_key,
            )
            logger.warning(
                "Gemini undertone request failed model=%s error_code=%s exc_type=%s http_code=%s api_status=%s latency_ms=%d detail=%s",
                self.model_name,
                error_code,
                type(exc).__name__,
                http_code,
                api_status,
                latency_ms,
                safe_detail,
            )
            return self._unavailable_response(
                error_code=error_code,
                explanation=explanation,
                recommendation="Silakan coba lagi nanti jika ingin melihat analisis Undertone.",
                latency_ms=latency_ms,
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
