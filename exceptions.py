"""Custom exceptions plus a helper that turns raw API errors into friendly ones.

Every failure in the app becomes a RAGError subclass, so the UI can show a clear
message instead of crashing - or worse, inventing an answer.
"""
import os
import re


class RAGError(Exception):
    """Base class for all application errors."""


class MissingAPIKeyError(RAGError): ...
class InvalidAPIKeyError(RAGError): ...
class APIUnavailableError(RAGError): ...
class RateLimitError(APIUnavailableError): ...
class InvalidConfigError(RAGError): ...
class UnsupportedFileTypeError(RAGError): ...
class InvalidDocumentError(RAGError): ...
class EmptyDocumentError(RAGError): ...
class EmbeddingError(RAGError): ...
class VectorStoreError(RAGError): ...
class EmptyKnowledgeBaseError(RAGError): ...
class NoRelevantDocumentsError(RAGError): ...
class InvalidQuestionError(RAGError): ...
class LLMResponseError(RAGError): ...


_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def redact(text: str) -> str:
    """Remove anything that looks like an API key before showing text to a user."""
    text = _GOOGLE_KEY_PATTERN.sub("[REDACTED]", text)
    key = os.getenv("GOOGLE_API_KEY", "")
    if key and key in text:
        text = text.replace(key, "[REDACTED]")
    return text


def translate_api_error(exc: Exception, default_cls=RAGError, context: str = "") -> RAGError:
    """Map a raw exception from Google/Chroma/etc. to one of our friendly errors."""
    if isinstance(exc, RAGError):
        return exc
    message = redact(str(exc))
    low = message.lower()
    prefix = f"{context}: " if context else ""

    if any(t in low for t in ("api key not valid", "api_key_invalid", "invalid api key",
                              "unauthenticated", "api key expired")):
        return InvalidAPIKeyError(prefix + "The Gemini API key was rejected. "
                                  "Check GOOGLE_API_KEY in your .env file.")
    if any(t in low for t in ("429", "quota", "rate limit", "resource_exhausted", "resource exhausted")):
        return RateLimitError(prefix + "Gemini API rate limit or quota reached. "
                              "Wait a minute and try again.")
    if any(t in low for t in ("503", "502", "unavailable", "timed out", "timeout", "deadline",
                              "connection", "name resolution", "network", "overloaded")):
        return APIUnavailableError(prefix + "The Gemini API is unreachable or overloaded. "
                                   "Check your internet connection and try again.")
    return default_cls(prefix + message)
