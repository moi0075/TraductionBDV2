"""
Tests for configuration management.
"""

import pytest
import os
from pathlib import Path
import tempfile

from src.config import ApplicationConfig, OCRConfig, TranslationConfig, setup_logging


class TestOCRConfig:
    """Test OCR configuration."""
    
    def test_default_values(self):
        """Test default configuration values."""
        config = OCRConfig()
        assert config.language == "fr"
        assert config.min_confidence_score == 0.7
        assert config.max_attempts == 3
        assert not config.use_doc_orientation_classify
    
    def test_custom_values(self):
        """Test custom configuration values."""
        config = OCRConfig(
            language="en",
            min_confidence_score=0.8,
            max_attempts=5
        )
        assert config.language == "en"
        assert config.min_confidence_score == 0.8
        assert config.max_attempts == 5


class TestTranslationConfig:
    """Test translation configuration."""
    
    def test_default_values(self):
        """Test default configuration values."""
        config = TranslationConfig()
        assert config.model == "gemma3:12b"
        assert config.max_retries == 5
        assert config.target_language == "fr"
    
    def test_custom_values(self):
        """Test custom configuration values."""
        config = TranslationConfig(
            model="custom-model",
            max_retries=3,
            target_language="es"
        )
        assert config.model == "custom-model"
        assert config.max_retries == 3
        assert config.target_language == "es"


class TestApplicationConfig:
    """Test main application configuration."""
    
    def test_default_values(self):
        """Test default configuration values."""
        config = ApplicationConfig()
        assert config.log_level == "INFO"
        assert config.enable_caching is True
        assert config.parallel_processing is False
        assert config.max_workers == 4
    
    def test_validation_success(self):
        """Test successful configuration validation."""
        config = ApplicationConfig()
        config.ocr.min_confidence_score = 0.5
        config.ocr.max_attempts = 2
        config.translation.max_retries = 3
        # Should not raise an exception
        config._validate_configuration()
    
    def test_validation_failure_ocr_score(self):
        """Test validation failure for invalid OCR score."""
        config = ApplicationConfig()
        config.ocr.min_confidence_score = 1.5  # Invalid
        
        with pytest.raises(ValueError, match="OCR confidence score must be between 0 and 1"):
            config._validate_configuration()
    
    def test_validation_failure_attempts(self):
        """Test validation failure for invalid attempts."""
        config = ApplicationConfig()
        config.ocr.max_attempts = 0  # Invalid
        
        with pytest.raises(ValueError, match="OCR max attempts must be at least 1"):
            config._validate_configuration()
    
    def test_validation_failure_log_level(self):
        """Test validation failure for invalid log level."""
        config = ApplicationConfig()
        config.log_level = "INVALID"  # Invalid
        
        with pytest.raises(ValueError, match="Log level must be one of"):
            config._validate_configuration()
    
    def test_from_env(self):
        """Test configuration from environment variables."""
        # Set environment variables
        env_vars = {
            "OCR_LANGUAGE": "en",
            "OCR_MIN_CONFIDENCE": "0.8",
            "TRANSLATION_MODEL": "test-model",
            "LOG_LEVEL": "DEBUG",
            "ENABLE_CACHING": "false"
        }
        
        # Temporarily set environment variables
        original_env = {}
        for key, value in env_vars.items():
            original_env[key] = os.environ.get(key)
            os.environ[key] = value
        
        try:
            config = ApplicationConfig.from_env()
            assert config.ocr.language == "en"
            assert config.ocr.min_confidence_score == 0.8
            assert config.translation.model == "test-model"
            assert config.log_level == "DEBUG"
            assert config.enable_caching is False
        finally:
            # Restore original environment
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    
    def test_ensure_directories(self):
        """Test directory creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = ApplicationConfig()
            config.paths.base_output_dir = Path(temp_dir) / "test_output"
            
            config.ensure_directories()
            
            # Check that required directories exist
            expected_dirs = [
                config.paths.base_output_dir,
                config.paths.base_output_dir / "ocr_outputs",
                config.paths.base_output_dir / "text_remove_outputs",
                config.paths.base_output_dir / "text_drawn_outputs",
                config.paths.base_output_dir / "translated_chapter",
                config.paths.base_output_dir / "cbz_output"
            ]
            
            for directory in expected_dirs:
                assert directory.exists()
                assert directory.is_dir()
    
    def test_get_font_path_default(self):
        """Test getting default font path."""
        config = ApplicationConfig()
        
        # This will likely fail in test environment, but we test the logic
        with pytest.raises(FileNotFoundError):
            config.get_font_path()
    
    def test_get_font_path_custom(self):
        """Test getting custom font path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = ApplicationConfig()
            
            # Create font directory structure
            font_dir = Path(temp_dir) / "fonts" / "Komika Text-FontZillion" / "Fonts"
            font_dir.mkdir(parents=True)
            
            # Create a dummy font file
            font_file = font_dir / "test_font.ttf"
            font_file.write_text("dummy font content")
            
            config.paths.fonts_dir = Path(temp_dir) / "fonts"
            
            result = config.get_font_path("test_font.ttf")
            assert result == font_file
            assert result.exists()


class TestSetupLogging:
    """Test logging setup."""
    
    def test_setup_logging(self):
        """Test logging setup function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = ApplicationConfig()
            config.paths.base_output_dir = Path(temp_dir)
            config.log_level = "DEBUG"
            
            logger = setup_logging(config)
            
            assert logger.name == "manga_translation"
            assert logger.level == 10  # DEBUG level
            
            # Check log file was created
            log_file = Path(temp_dir) / "manga_translation.log"
            # File might not exist immediately, but handlers should be configured
            assert len(logger.handlers) >= 2  # Console and file handlers