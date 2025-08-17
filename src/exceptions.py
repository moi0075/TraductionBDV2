"""
Custom exceptions for the manga translation pipeline.
"""


class MangaTranslationError(Exception):
    """Base exception for manga translation errors."""
    pass


class OCRError(MangaTranslationError):
    """Raised when OCR processing fails."""
    pass


class TranslationError(MangaTranslationError):
    """Raised when translation fails."""
    pass


class ImageProcessingError(MangaTranslationError):
    """Raised when image processing fails."""
    pass


class ConfigurationError(MangaTranslationError):
    """Raised when configuration is invalid."""
    pass


class FileSystemError(MangaTranslationError):
    """Raised when file system operations fail."""
    pass


class ProcessError(MangaTranslationError):
    """Raised when external process operations fail."""
    pass


class ValidationError(MangaTranslationError):
    """Raised when input validation fails."""
    pass