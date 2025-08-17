"""
Professional manga translation application entry point.
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional
import signal
import time

from .config import ApplicationConfig, setup_logging
from .pipeline import MangaTranslationPipeline
from .exceptions import MangaTranslationError


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    logger = logging.getLogger(__name__)
    logger.info(f"Received signal {signum}, shutting down gracefully...")
    sys.exit(0)


def setup_signal_handlers():
    """Setup signal handlers for graceful shutdown."""
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def create_argument_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Professional Manga Translation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all manga series
  python -m src.main
  
  # Process specific series
  python -m src.main --series "my-manga-series"
  
  # Use custom configuration
  python -m src.main --config config.json
  
  # Enable debug logging
  python -m src.main --log-level DEBUG
  
  # Enable parallel processing
  python -m src.main --parallel --workers 4
        """
    )
    
    parser.add_argument(
        "--series",
        type=str,
        help="Process specific manga series by name"
    )
    
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Input directory containing manga scans"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=Path,
        help="Output directory for translated files"
    )
    
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable parallel processing"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker threads for parallel processing"
    )
    
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching for OCR and translation"
    )
    
    parser.add_argument(
        "--ocr-model",
        type=str,
        default="fr",
        help="OCR language model"
    )
    
    parser.add_argument(
        "--translation-model",
        type=str,
        default="gemma3:12b",
        help="Translation model name"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without actual processing"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="Manga Translation Pipeline 2.0.0"
    )
    
    return parser


def load_configuration(args: argparse.Namespace) -> ApplicationConfig:
    """Load and customize configuration based on command line arguments."""
    # Start with environment-based configuration
    config = ApplicationConfig.from_env()
    
    # Override with command line arguments
    if args.input_dir:
        config.paths.base_input_dir = args.input_dir
    
    if args.output_dir:
        config.paths.base_output_dir = args.output_dir
    
    if args.log_level:
        config.log_level = args.log_level
    
    if args.parallel:
        config.parallel_processing = True
    
    if args.workers:
        config.max_workers = args.workers
    
    if args.no_cache:
        config.enable_caching = False
    
    if args.ocr_model:
        config.ocr.language = args.ocr_model
    
    if args.translation_model:
        config.translation.model = args.translation_model
    
    return config


def validate_environment(config: ApplicationConfig) -> None:
    """Validate that the environment is properly set up."""
    logger = logging.getLogger(__name__)
    
    # Check input directory
    if not config.paths.base_input_dir.exists():
        raise MangaTranslationError(f"Input directory does not exist: {config.paths.base_input_dir}")
    
    # Check font directory
    try:
        config.get_font_path()
    except FileNotFoundError as e:
        logger.warning(f"Font not found: {e}")
        logger.warning("Text overlay may not work properly")
    
    # Create output directories
    config.ensure_directories()
    
    logger.info("Environment validation completed")


def perform_dry_run(config: ApplicationConfig, series_name: Optional[str] = None) -> None:
    """Perform a dry run to show what would be processed."""
    logger = logging.getLogger(__name__)
    
    logger.info("=== DRY RUN MODE ===")
    logger.info(f"Input directory: {config.paths.base_input_dir}")
    logger.info(f"Output directory: {config.paths.base_output_dir}")
    logger.info(f"OCR model: {config.ocr.language}")
    logger.info(f"Translation model: {config.translation.model}")
    logger.info(f"Parallel processing: {config.parallel_processing}")
    logger.info(f"Max workers: {config.max_workers}")
    logger.info(f"Caching enabled: {config.enable_caching}")
    
    from .core import FileManager
    file_manager = FileManager(config.paths.base_input_dir.parent)
    
    total_chapters = 0
    total_pages = 0
    
    for chapter_path, image_files in file_manager.iterate_manga_structure(config.paths.base_input_dir):
        if series_name and chapter_path.parent.name != series_name:
            continue
        
        total_chapters += 1
        total_pages += len(image_files)
        
        logger.info(f"Would process: {chapter_path.parent.name}/{chapter_path.name} ({len(image_files)} pages)")
    
    logger.info(f"Total: {total_chapters} chapters, {total_pages} pages")
    logger.info("=== END DRY RUN ===")


def main() -> None:
    """Main application entry point."""
    # Setup signal handlers
    setup_signal_handlers()
    
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = load_configuration(args)
        
        # Setup logging
        logger = setup_logging(config)
        logger.info("Manga Translation Pipeline starting...")
        
        # Validate environment
        validate_environment(config)
        
        # Perform dry run if requested
        if args.dry_run:
            perform_dry_run(config, args.series)
            return
        
        # Create and run pipeline
        start_time = time.time()
        pipeline = MangaTranslationPipeline(config)
        
        logger.info("Starting manga processing...")
        chapter_results = pipeline.process_manga_series(args.series)
        
        total_time = time.time() - start_time
        
        # Log summary
        successful_chapters = sum(1 for r in chapter_results if r.success_rate > 0.5)
        logger.info(f"Processing completed in {total_time:.2f}s")
        logger.info(f"Successfully processed {successful_chapters}/{len(chapter_results)} chapters")
        
        # Log statistics
        stats = pipeline.get_statistics()
        if stats.total_pages > 0:
            logger.info(f"Overall success rate: {(stats.successful_pages / stats.total_pages) * 100:.1f}%")
    
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    
    except MangaTranslationError as e:
        logger.error(f"Translation pipeline error: {e}")
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()