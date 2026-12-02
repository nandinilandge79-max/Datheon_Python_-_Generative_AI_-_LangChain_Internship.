"""
Shared Google Gemini API client wrapper using the official Google Gen AI SDK.
"""

from typing import Any, Dict
import config
from utils.json_handler import parse_json_string


class GeminiExtractionError(RuntimeError):
    """Raised when Gemini API extraction fails or returns unusable output."""


def generate_structured_json(prompt: str) -> Dict[str, Any]:
    """
    Send an extraction prompt to Google Gemini and return a parsed JSON dictionary.

    Raises:
        GeminiExtractionError: If the API key is missing, the SDK is unavailable,
            the API request fails, or the response is not valid JSON.
    """
    if not config.is_api_configured():
        raise GeminiExtractionError(
            "GEMINI_API_KEY is not configured. Set it in .env or run with --demo."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiExtractionError(
            "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
    except Exception as exc:
        raise GeminiExtractionError(f"Gemini API request failed: {exc}") from exc

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise GeminiExtractionError("Gemini API returned an empty response.")

    try:
        return parse_json_string(raw_text)
    except ValueError as exc:
        raise GeminiExtractionError(f"Gemini API returned invalid JSON: {exc}") from exc
