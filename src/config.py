"""
Configuration management with validation and security best practices.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import logging


# Supported image file extensions
SUPPORTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff']


def get_image_files_from_directory(directory_path: Path) -> list[Path]:
    """Get all supported image files from a directory with natural sorting."""
    import re
    
    def natural_sort_key(filename: str):
        try:
            return [int(text) if text.isdigit() else text.lower() 
                   for text in re.split(r'(\d+)', filename)]
        except Exception:
            return [filename.lower()]
    
    image_files = []
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        image_files.extend(directory_path.glob(f"*{ext}"))
    return sorted(image_files, key=lambda p: natural_sort_key(p.name))


@dataclass
class OCRConfig:
    """OCR-specific configuration."""
    language: str = "fr"  # Langue par défaut (français pour textes latins)
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = False
    min_confidence_score: float = 0.7
    max_attempts: int = 3
    # Nouveaux paramètres pour la sélection manuelle
    auto_detect_script: bool = False  # Auto-détection désactivée par défaut
    fallback_models: list = None  # Liste des modèles à tester si auto-détection
    
    def __post_init__(self):
        if self.fallback_models is None:
            self.fallback_models = ["fr", "ch", "japan", "korean", "en"]


@dataclass
class TranslationConfig:
    """Translation-specific configuration."""
    model: str = "gemma3:12b"
    max_retries: int = 5
    timeout_seconds: int = 120
    source_language: str = "auto"
    target_language: str = "fr"


@dataclass
class OCRFilterConfig:
    """OCR filter-specific configuration."""
    model: str = "gemma3:12b"  # Model for OCR artifact filtering
    max_retries: int = 3
    timeout_seconds: int = 60
    enabled: bool = False


@dataclass
class ImageProcessingConfig:
    """Image processing configuration."""
    max_image_size: Optional[int] = None
    cluster_margin_factor: float = 0.2
    text_overlay_font_size: int = 1000
    text_overlay_margin: int = 2
    line_spacing_percent: float = -20.0
    default_font_name: str = "komtxtb_.ttf"


@dataclass
class PathsConfig:
    """Directory paths configuration."""
    base_input_dir: Path = field(default_factory=lambda: Path("inputs/scans"))
    base_output_dir: Path = field(default_factory=lambda: Path("outputs"))
    fonts_dir: Path = field(default_factory=lambda: Path("inputs/fonts"))
    temp_dir: Path = field(default_factory=lambda: Path("temp"))
    
    def __post_init__(self):
        """Convert strings to Path objects if needed."""
        for field_name in ["base_input_dir", "base_output_dir", "fonts_dir", "temp_dir"]:
            value = getattr(self, field_name)
            if isinstance(value, str):
                setattr(self, field_name, Path(value))


@dataclass
class ApplicationConfig:
    """Main application configuration."""
    ocr: OCRConfig = field(default_factory=OCRConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    ocr_filter: OCRFilterConfig = field(default_factory=OCRFilterConfig)
    image_processing: ImageProcessingConfig = field(default_factory=ImageProcessingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    
    # Application settings
    log_level: str = "DEBUG"
    enable_caching: bool = True
    parallel_processing: bool = False
    max_workers: int = 4
    
    def __post_init__(self):
        """Post-initialization validation."""
        self._validate_configuration()
    
    def _validate_configuration(self) -> None:
        """Validate configuration values."""
        if self.ocr.min_confidence_score < 0 or self.ocr.min_confidence_score > 1:
            raise ValueError("OCR confidence score must be between 0 and 1")
        
        if self.ocr.max_attempts < 1:
            raise ValueError("OCR max attempts must be at least 1")
        
        if self.translation.max_retries < 1:
            raise ValueError("Translation max retries must be at least 1")
        
        if self.image_processing.cluster_margin_factor < 0:
            raise ValueError("Cluster margin factor must be non-negative")
        
        # Validate log level
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(f"Log level must be one of {valid_log_levels}")
    
    @classmethod
    def from_env(cls) -> "ApplicationConfig":
        """Create configuration from environment variables."""
        config = cls()
        
        # OCR settings
        if env_lang := os.getenv("OCR_LANGUAGE"):
            config.ocr.language = env_lang
        if env_score := os.getenv("OCR_MIN_CONFIDENCE"):
            config.ocr.min_confidence_score = float(env_score)
        if env_attempts := os.getenv("OCR_MAX_ATTEMPTS"):
            config.ocr.max_attempts = int(env_attempts)
        
        # Translation settings
        if env_model := os.getenv("TRANSLATION_MODEL"):
            config.translation.model = env_model
        if env_retries := os.getenv("TRANSLATION_MAX_RETRIES"):
            config.translation.max_retries = int(env_retries)
        
        # Path settings
        if env_input := os.getenv("INPUT_DIR"):
            config.paths.base_input_dir = Path(env_input)
        if env_output := os.getenv("OUTPUT_DIR"):
            config.paths.base_output_dir = Path(env_output)
        
        # Application settings
        if env_log_level := os.getenv("LOG_LEVEL"):
            config.log_level = env_log_level.upper()
        if env_caching := os.getenv("ENABLE_CACHING"):
            config.enable_caching = env_caching.lower() in ("true", "1", "yes")
        
        return config
    
    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        directories = [
            self.paths.base_output_dir,
            self.paths.temp_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Les dossiers translated_chapter et cbz_output sont créés dynamiquement
        # par le pipeline selon les besoins (sauvegarde incrémentale)
    
    def get_font_path(self, font_name: Optional[str] = None) -> Path:
        """Get path to font file with validation."""
        font_name = font_name or self.image_processing.default_font_name
        font_path = self.paths.fonts_dir / "Komika Text-FontZillion" / "Fonts" / font_name
        
        if not font_path.exists():
            raise FileNotFoundError(f"Font file not found: {font_path}")
        
        return font_path


def setup_logging(config: ApplicationConfig) -> logging.Logger:
    """Setup application logging."""
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.paths.base_output_dir / "manga_translation.log")
        ]
    )
    
    return logging.getLogger("manga_translation")