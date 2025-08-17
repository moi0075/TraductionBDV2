"""
Core modules for the manga translation pipeline.
"""

from .ocr_service import OCRService
from .translation_service import OllamaTranslationService as TranslationService
from .image_processor import ImageProcessor
from .file_manager import FileManager

__all__ = [
    'OCRService',
    'TranslationService', 
    'ImageProcessor',
    'FileManager'
]