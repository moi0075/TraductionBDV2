"""
Main manga translation pipeline with professional architecture.
"""

import logging
import time
from typing import List, Dict, Optional, Any
from pathlib import Path
import concurrent.futures
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import ApplicationConfig
from .models import ProcessingResult, ChapterResult, TextCluster, TranslationResult
from .core import OCRService, TranslationService, ImageProcessor, FileManager
from .core.translation_service import OllamaTranslationService
from .core.ocr_filter_service import OllamaOCRFilterService
from .core.context_service import MangaContextService
from .exceptions import MangaTranslationError, OCRError, TranslationError, ImageProcessingError


logger = logging.getLogger(__name__)


@dataclass
class PipelineStats:
    """Statistics for pipeline execution."""
    total_pages: int = 0
    successful_pages: int = 0
    failed_pages: int = 0
    total_processing_time: float = 0.0
    average_time_per_page: float = 0.0
    total_text_regions: int = 0
    total_clusters: int = 0


class MangaTranslationPipeline:
    """
    Professional manga translation pipeline with comprehensive error handling.
    
    Features:
    - Modular service architecture
    - Comprehensive error handling and recovery
    - Progress tracking and statistics
    - Configurable parallel processing
    - Detailed logging and monitoring
    - Graceful degradation on failures
    """
    
    def __init__(self, config: ApplicationConfig, enable_ocr_filter: bool = False):
        self.config = config
        self.stats = PipelineStats()
        self.enable_ocr_filter = enable_ocr_filter
        self._stop_requested = False  # Flag for stopping processing
        
        # Initialize services
        self.ocr_service = OCRService(config.ocr)
        
        self.translation_service = OllamaTranslationService(config.translation)
        
        # OCR filter service (optionnel)
        self.ocr_filter_service = None
        if enable_ocr_filter:
            self.ocr_filter_service = OllamaOCRFilterService(config.ocr_filter)
            logger.info("OCR filter service enabled")
        
        # Context service for manga story context
        self.context_service = MangaContextService()
        
        self.image_processor = ImageProcessor(config.image_processing)
        
        self.file_manager = FileManager(config.paths.base_output_dir)
        
        logger.info(f"MangaTranslationPipeline initialized (OCR filter: {'enabled' if enable_ocr_filter else 'disabled'})")
    
    def request_stop(self):
        """Request pipeline to stop processing."""
        self._stop_requested = True
        logger.info("Stop requested for pipeline")
    
    def is_stop_requested(self) -> bool:
        """Check if stop has been requested."""
        return self._stop_requested
    
    def reset_stop_flag(self):
        """Reset stop flag for new processing."""
        self._stop_requested = False
    
    def _check_stop_and_return_early(self, operation_name: str = "operation") -> bool:
        """Check if stop is requested and log if true."""
        if self._stop_requested:
            logger.info(f"Processing stopped during {operation_name}")
            return True
        return False
    
    def _validate_processing_prerequisites(self, chapter_path: Path, image_files: List[Path]) -> bool:
        """Validate prerequisites for processing and log issues."""
        if not image_files:
            logger.warning(f"No image files found in chapter: {chapter_path.name}")
            return False
        
        if self._check_stop_and_return_early(f"prerequisite validation for {chapter_path.name}"):
            return False
        
        logger.debug(f"Processing prerequisites validated for {chapter_path.name}: {len(image_files)} images")
        return True
    
    def _update_statistics(self, total_pages: int, successful_pages: int, failed_pages: int, processing_time: float):
        """Update pipeline statistics atomically."""
        self.stats.total_pages += total_pages
        self.stats.successful_pages += successful_pages
        self.stats.failed_pages += failed_pages
        self.stats.total_processing_time += processing_time
        
        logger.debug(f"Statistics updated: +{total_pages} pages, +{successful_pages} successful, +{processing_time:.2f}s")
    
    def _setup_output_directories(self) -> None:
        """Setup required output directories."""
        try:
            self.config.ensure_directories()
            
            # Plus besoin de nettoyer les dossiers temporaires (traitement en mémoire)
            
            logger.info("Output directories setup completed")
        
        except Exception as e:
            logger.error(f"Failed to setup output directories: {e}")
            raise MangaTranslationError(f"Directory setup failed: {e}")
    
    def _process_single_page(self, image_path: Path, context: Optional[str] = None) -> ProcessingResult:
        """
        Process a single manga page through the complete pipeline.
        
        Args:
            image_path: Path to the manga page image
            context: Optional story context for better translation
            
        Returns:
            Processing result with success/failure information
        """
        page_start_time = time.time()
        
        # Check for stop request at the beginning
        if self._check_stop_and_return_early(f"page processing: {image_path.name}"):
            return ProcessingResult(
                image_path=image_path,
                text_clusters=[],
                translations={},
                processing_time=0.0,
                success=False,
                error_message="Processing stopped by user request"
            )
        
        try:
            logger.info(f"Processing page: {image_path.name}")
            
            # Step 1: Load image and perform OCR
            image_array, scale_factor = self.image_processor.load_image_as_numpy(
                image_path, 
                self.config.image_processing.max_image_size
            )
            
            print(f"🔍 DEBUG - Avant OCR, modèle configuré: {self.ocr_service.config.language}")
            
            clusters = self.ocr_service.process_image(
                image_array,
                self.config.image_processing.cluster_margin_factor
            )
            
            print(f"\n📋 === CLUSTERS OCR DÉTECTÉS dans {image_path.name} ===")
            if clusters:
                for cluster in clusters:
                    print(f"   🔤 Cluster {cluster.cluster_id}: '{cluster.combined_text}' (confiance: {cluster.average_confidence:.2f})")
            else:
                print(f"   ❌ Aucun cluster détecté")
            print(f"📋 === FIN CLUSTERS OCR: {len(clusters)} clusters ===\n")
            
            print(f"🔍 DEBUG - Après OCR, modèle utilisé: {self.ocr_service.config.language}")
            
            if not clusters:
                print(f"❌ AUCUN TEXTE DÉTECTÉ dans {image_path.name}")
                logger.warning(f"No text detected in {image_path.name}")
                # Copy original image to output
                output_path = self._get_output_path(image_path)
                self.file_manager.safe_copy_file(image_path, output_path)
                
                processing_time = time.time() - page_start_time
                return ProcessingResult(
                    image_path=image_path,
                    text_clusters=[],
                    translations={},
                    processing_time=processing_time,
                    success=True,
                    error_message="No text detected"
                )
            
            # Step 1.5: Filter OCR artifacts if enabled
            if self.enable_ocr_filter and self.ocr_filter_service:
                print(f"🔍 FILTRAGE OCR ACTIVÉ - Analyse de {len(clusters)} clusters...")
                filtered_clusters = self._filter_ocr_artifacts(clusters)
                
                if len(filtered_clusters) < len(clusters):
                    print(f"🧹 FILTRAGE TERMINÉ: {len(filtered_clusters)}/{len(clusters)} clusters conservés")
                    clusters = filtered_clusters
                    
                    if not clusters:
                        print(f"❌ AUCUN CLUSTER VALIDE après filtrage dans {image_path.name}")
                        logger.warning(f"No valid clusters after filtering in {image_path.name}")
                        # Copy original image to output
                        output_path = self._get_output_path(image_path)
                        self.file_manager.safe_copy_file(image_path, output_path)
                        
                        processing_time = time.time() - page_start_time
                        return ProcessingResult(
                            image_path=image_path,
                            text_clusters=[],
                            translations={},
                            processing_time=processing_time,
                            success=True,
                            error_message="No valid clusters after OCR filtering"
                        )
                else:
                    print(f"✅ FILTRAGE TERMINÉ: Tous les {len(clusters)} clusters conservés")
            else:
                print(f"⚠️ FILTRAGE OCR DÉSACTIVÉ - Traitement de tous les {len(clusters)} clusters")
            
            # Step 2: Extract text region crops (in memory)
            cropped_images = self.image_processor.extract_text_region_crops(
                image_array, clusters
            )
            
            # Step 3: Generate text removal patches (in memory)
            patch_images = self.image_processor.generate_text_removal_patches_memory(
                cropped_images
            )
            
            # Check for stop request before translation (potentially long operation)
            if self._check_stop_and_return_early(f"translation for page: {image_path.name}"):
                # Copy original image to output before returning
                output_path = self._get_output_path(image_path)
                self.file_manager.safe_copy_file(image_path, output_path)
                
                processing_time = time.time() - page_start_time
                return ProcessingResult(
                    image_path=image_path,
                    text_clusters=clusters,
                    translations={},
                    processing_time=processing_time,
                    success=False,
                    error_message="Processing stopped before translation"
                )
            
            # Step 4: Filter clusters by length before processing
            print(f"\n📏 === FILTRAGE PRINCIPAL PAR LONGUEUR (≤3 caractères) ===")
            filtered_clusters = []
            
            for cluster in clusters:
                text_length = len(cluster.combined_text.strip())
                if text_length <= 3:
                    print(f"   ❌ CLUSTER {cluster.cluster_id} REJETÉ (longueur {text_length}): '{cluster.combined_text}'")
                    # Ne pas ajouter aux clusters filtrés
                else:
                    print(f"   ✅ CLUSTER {cluster.cluster_id} GARDÉ (longueur {text_length}): '{cluster.combined_text}'")
                    filtered_clusters.append(cluster)
            
            print(f"📏 === FIN FILTRAGE PRINCIPAL: {len(clusters) - len(filtered_clusters)}/{len(clusters)} rejetés ===\n")
            
            # Step 5: Translate filtered clusters only
            translations = self._translate_clusters(filtered_clusters, context)
            
            # Step 6: Generate text overlays (in memory) only for filtered clusters
            print(f"🎨 GÉNÉRATION DES OVERLAYS POUR {len(filtered_clusters)} CLUSTERS FILTRÉS")
            font_path = self.config.get_font_path()
            print(f"📝 POLICE UTILISÉE: {font_path}")
            overlay_images = self.image_processor.generate_text_overlays_memory(
                patch_images, filtered_clusters, translations, font_path,
                font_size=self.config.image_processing.text_overlay_font_size,
                margin=self.config.image_processing.text_overlay_margin
            )
            print(f"✅ {len(overlay_images)} OVERLAYS GÉNÉRÉS")
            
            # Step 7: Composite final image (in memory) with filtered clusters only
            print(f"🖼️ COMPOSITION FINALE AVEC {len(overlay_images)} OVERLAYS")
            final_image_array = self.image_processor.composite_final_image_memory(
                image_array, filtered_clusters, overlay_images, translations
            )
            print(f"✅ IMAGE FINALE COMPOSÉE")
            
            # Step 7: Save final result
            final_image_path = self._save_final_image(final_image_array, image_path)
            
            processing_time = time.time() - page_start_time
            
            # Update statistics (using filtered clusters only)
            self.stats.total_text_regions += sum(len(cluster.text_regions) for cluster in filtered_clusters)
            self.stats.total_clusters += len(filtered_clusters)
            
            logger.info(f"Successfully processed {image_path.name} in {processing_time:.2f}s")
            
            return ProcessingResult(
                image_path=image_path,
                text_clusters=filtered_clusters,  # Return only filtered clusters
                translations=translations,
                processing_time=processing_time,
                success=True
            )
        
        except Exception as e:
            processing_time = time.time() - page_start_time
            logger.error(f"Failed to process {image_path.name}: {e}")
            
            return ProcessingResult(
                image_path=image_path,
                text_clusters=[],
                translations={},
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def _translate_clusters(self, clusters: List[TextCluster], context: Optional[str] = None) -> Dict[int, TranslationResult]:
        """Translate text from all clusters with optional context."""
        if not clusters:
            print("❌ AUCUN CLUSTER À TRADUIRE")
            return {}
        
        context_info = f" (avec contexte: {len(context)} chars)" if context else ""
        print(f"🔤 TRADUCTION DE {len(clusters)} CLUSTERS{context_info}:")
        for cluster in clusters:
            print(f"  - Cluster {cluster.cluster_id}: '{cluster.combined_text}'")
        
        try:
            # Extract texts from clusters (déjà filtrés dans _process_single_page)
            texts = [cluster.combined_text for cluster in clusters]
            
            print(f"🔤 DEBUG PIPELINE - Langues utilisées: {self.config.translation.source_language} → {self.config.translation.target_language}")
            print(f"🔍 DEBUG PIPELINE - Modèle OCR configuré: {self.config.ocr.language}")
            print(f"📝 PIPELINE - {len(texts)} textes à traduire (déjà filtrés)")
            
            # Si aucun texte à traduire
            if not texts:
                print("❌ AUCUN TEXTE À TRADUIRE")
                return {}
            
            # Perform batch translation with context
            translation_results = self.translation_service.translate_batch(
                texts,
                self.config.translation.source_language,
                self.config.translation.target_language,
                context
            )
            
            print(f"✅ TRADUCTIONS REÇUES: {len(translation_results)} résultats")
            
            # Map results back to cluster IDs
            translations = {}
            for cluster, result in zip(clusters, translation_results):
                translations[cluster.cluster_id] = result
                print(f"📝 CLUSTER {cluster.cluster_id} TRADUIT: '{result.translated_text}'")
            
            print(f"🔄 MAPPING FINAL: {len(translations)} résultats totaux")
            return translations
        
        except TranslationError as e:
            print(f"❌ ERREUR TRADUCTION: {e}")
            logger.error(f"Translation failed: {e}")
            # Return empty translations to continue processing
            return {}
        except Exception as e:
            print(f"❌ ERREUR INATTENDUE: {e}")
            logger.error(f"Unexpected error during translation: {e}")
            return {}
    
    def _generate_text_overlays(self, clusters: List[TextCluster], translations: Dict[int, TranslationResult],
                               patch_paths: List[Path], output_dir: Path) -> List[Path]:
        """Generate text overlay images for each cluster."""
        overlay_paths = []
        font_path = self.config.get_font_path()
        
        for cluster in clusters:
            try:
                # Find corresponding patch file
                patch_file = None
                for patch_path in patch_paths:
                    if f"cluster_{cluster.cluster_id}" in patch_path.name:
                        patch_file = patch_path
                        break
                
                if not patch_file or not patch_file.exists():
                    logger.warning(f"No patch file found for cluster {cluster.cluster_id}")
                    continue
                
                # Get translation text
                translation = translations.get(cluster.cluster_id)
                if not translation:
                    logger.warning(f"No translation found for cluster {cluster.cluster_id}")
                    continue
                
                text = translation.translated_text
                
                # Determine text color based on patch brightness
                brightness = self.image_processor.calculate_average_brightness(patch_file)
                text_color = (0, 0, 0) if brightness > 127 else (255, 255, 255)
                
                # Generate text overlay
                output_path = output_dir / patch_file.name
                self.image_processor.draw_text_on_image(
                    image_path=patch_file,
                    text=text,
                    font_path=font_path,
                    output_path=output_path,
                    font_size=self.config.image_processing.text_overlay_font_size,
                    margin=self.config.image_processing.text_overlay_margin,
                    text_color=text_color
                )
                
                overlay_paths.append(output_path)
            
            except Exception as e:
                logger.error(f"Failed to generate overlay for cluster {cluster.cluster_id}: {e}")
                continue
        
        return overlay_paths
    
    def _filter_ocr_artifacts(self, clusters: List[TextCluster]) -> List[TextCluster]:
        """
        Filter OCR artifacts using LLM.
        
        Args:
            clusters: List of text clusters from OCR
            
        Returns:
            List of filtered clusters (only real text)
        """
        if not self.ocr_filter_service or not clusters:
            return clusters
        
        try:
            # Convert TextCluster objects to dict format for LLM
            clusters_dict = []
            for cluster in clusters:
                cluster_dict = {
                    "cluster_id": cluster.cluster_id,
                    "text": cluster.combined_text,
                    "bbox": [
                        float(cluster.bounding_box[0]),
                        float(cluster.bounding_box[1]), 
                        float(cluster.bounding_box[2]),
                        float(cluster.bounding_box[3])
                    ],
                    "confidence": float(cluster.average_confidence),
                    "num_regions": len(cluster.text_regions)
                }
                clusters_dict.append(cluster_dict)
            
            # Apply OCR filtering
            filtered_dict = self.ocr_filter_service.filter_ocr_artifacts(clusters_dict)
            
            # Get only the real text clusters
            real_text_dict = self.ocr_filter_service.get_real_text_clusters(filtered_dict)
            
            # Map back to TextCluster objects
            real_cluster_ids = {cluster['cluster_id'] for cluster in real_text_dict}
            
            filtered_clusters = []
            for cluster in clusters:
                if cluster.cluster_id in real_cluster_ids:
                    filtered_clusters.append(cluster)
            
            logger.info(f"OCR filtering: {len(filtered_clusters)}/{len(clusters)} clusters kept as real text")
            
            return filtered_clusters
            
        except Exception as e:
            logger.error(f"OCR filtering failed: {e}")
            logger.warning("Proceeding without filtering")
            # Return original clusters if filtering fails
            return clusters
    
    def _get_chapter_context(self, chapter_path: Path) -> Optional[str]:
        """
        Get story context for a chapter.
        
        Args:
            chapter_path: Path to the chapter directory
            
        Returns:
            Story context or None if not found
        """
        try:
            context = self.context_service.get_context_for_chapter(chapter_path)
            if context:
                logger.info(f"Using story context for chapter: {chapter_path.name}")
            else:
                logger.debug(f"No story context found for chapter: {chapter_path.name}")
            return context
        except Exception as e:
            logger.error(f"Failed to load context for chapter {chapter_path.name}: {e}")
            return None

    def _save_final_image(self, image_array: np.ndarray, original_image_path: Path) -> Path:
        """
        Save the final processed image array to disk.
        
        Args:
            image_array: Final processed image as numpy array
            original_image_path: Path to original image (for determining output path)
            
        Returns:
            Path to saved final image
        """
        try:
            # Calculate output path (same logic as before)
            try:
                rel_path = original_image_path.relative_to(self.config.paths.base_input_dir)
            except ValueError:
                # If input is not under base input dir, try to preserve at least 2 levels (manga/chapitre)
                parts = original_image_path.parts
                if len(parts) >= 3:  # Au moins parent/parent/file
                    # Prendre les 2 derniers dossiers + le fichier
                    rel_path = Path(parts[-3]) / parts[-2] / parts[-1]
                else:
                    # Fallback: use filename only
                    rel_path = Path(original_image_path.name)
            
            # Créer le dossier translated_chapter s'il n'existe pas
            translated_chapter_dir = self.config.paths.base_output_dir / "translated_chapter"
            translated_chapter_dir.mkdir(parents=True, exist_ok=True)
            
            # Change extension to PNG and place in translated_chapter directory
            output_path = translated_chapter_dir / rel_path.with_suffix('.png')
            
            # Ensure output directory exists (pour les sous-dossiers manga/chapitre)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Sauvegarde incrémentale : remplace seulement l'image actuelle
            
            # Convert numpy array to PIL Image and save
            pil_image = Image.fromarray(image_array)
            pil_image.save(output_path, 'PNG', optimize=True)
            
            logger.debug(f"Saved final image: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to save final image: {e}")
            raise ImageProcessingError(f"Final image save failed: {e}")
    
    def _composite_final_image(self, original_image_path: Path, clusters: List[TextCluster],
                             overlay_paths: List[Path], translations: Dict[int, TranslationResult]) -> Path:
        """Composite the final translated image."""
        output_path = self._get_output_path(original_image_path)
        
        try:
            # Start with a copy of the original image
            current_image = self.file_manager.safe_copy_file(original_image_path, output_path)
            
            # Paste each text overlay at the appropriate position
            for cluster in clusters:
                try:
                    # Find corresponding overlay
                    overlay_file = None
                    for overlay_path in overlay_paths:
                        if f"cluster_{cluster.cluster_id}" in overlay_path.name:
                            overlay_file = overlay_path
                            break
                    
                    if not overlay_file or not overlay_file.exists():
                        continue
                    
                    # Get cluster position
                    x_min, y_min, x_max, y_max = cluster.bounding_box
                    
                    # Paste overlay
                    self.image_processor.paste_image_on_image(
                        base_image_path=current_image,
                        overlay_image_path=overlay_file,
                        x=int(x_min),
                        y=int(y_min),
                        output_path=current_image
                    )
                
                except Exception as e:
                    logger.error(f"Failed to paste overlay for cluster {cluster.cluster_id}: {e}")
                    continue
            
            return current_image
        
        except Exception as e:
            logger.error(f"Failed to composite final image: {e}")
            # Fallback: copy original image
            return self.file_manager.safe_copy_file(original_image_path, output_path)
    
    def _get_output_path(self, input_path: Path) -> Path:
        """Generate output path for a processed image."""
        # Convert input path to relative path from input directory
        try:
            rel_path = input_path.relative_to(self.config.paths.base_input_dir)
        except ValueError:
            # If input is not under base input dir, use filename only
            rel_path = Path(input_path.name)
        
        # Change extension to PNG and place in translated_chapter directory
        output_path = self.config.paths.base_output_dir / "translated_chapter" / rel_path.with_suffix('.png')
        
        return output_path
    
    def process_chapter(self, chapter_path: Path, image_files: List[Path]) -> ChapterResult:
        """
        Process an entire chapter (collection of pages).
        
        Args:
            chapter_path: Path to the chapter directory
            image_files: List of image files in the chapter
            
        Returns:
            Chapter processing result
        """
        chapter_start_time = time.time()
        
        logger.info(f"Processing chapter: {chapter_path.name} ({len(image_files)} pages)")
        
        # Validate prerequisites early
        if not self._validate_processing_prerequisites(chapter_path, image_files):
            return ChapterResult(
                chapter_name=chapter_path.name,
                chapter_path=chapter_path,
                pages=[],
                cbz_path=None,
                total_processing_time=time.time() - chapter_start_time
            )
        
        # Get story context for this chapter
        context = self._get_chapter_context(chapter_path)
        logger.info(f"Chapter context: {'found' if context else 'not found'}")
        
        # Setup output directories
        self._setup_output_directories()
        
        page_results = []
        
        if self.config.parallel_processing and len(image_files) > 1:
            # Parallel processing with context
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                future_to_path = {executor.submit(self._process_single_page, img_path, context): img_path 
                                 for img_path in image_files}
                
                for future in concurrent.futures.as_completed(future_to_path):
                    # Check for stop request before getting result
                    if self._check_stop_and_return_early("parallel chapter processing"):
                        # Cancel remaining futures
                        for f in future_to_path:
                            f.cancel()
                        break
                    
                    try:
                        result = future.result(timeout=30)  # Add timeout for responsiveness
                        page_results.append(result)
                    except concurrent.futures.TimeoutError:
                        logger.warning(f"Page processing timed out for {future_to_path.get(future, 'unknown')}")
                        continue
                    except Exception as e:
                        logger.error(f"Error processing page {future_to_path.get(future, 'unknown')}: {e}")
                        continue
        else:
            # Sequential processing with context
            for image_file in image_files:
                # Check for stop request
                if self._check_stop_and_return_early("sequential chapter processing"):
                    break
                    
                result = self._process_single_page(image_file, context)
                page_results.append(result)
        
        # Sort results by natural order (page1, page2, ..., page10, page11)
        def natural_sort_key(path_str: str):
            import re
            try:
                return [int(text) if text.isdigit() else text.lower() 
                       for text in re.split(r'(\d+)', Path(path_str).name)]
            except Exception:
                return [Path(path_str).name.lower()]
        
        page_results.sort(key=lambda r: natural_sort_key(str(r.image_path)))
        
        # Generate CBZ file (optionnel - créé à la demande)
        cbz_path = None
        
        # Calculate statistics efficiently
        successful_pages = sum(1 for r in page_results if r.success)
        failed_pages = len(page_results) - successful_pages
        total_time = time.time() - chapter_start_time
        
        # Update global statistics atomically
        self._update_statistics(len(page_results), successful_pages, failed_pages, total_time)
        
        logger.info(f"Chapter {chapter_path.name} completed: {successful_pages}/{len(page_results)} pages successful in {total_time:.2f}s")
        
        return ChapterResult(
            chapter_name=chapter_path.name,
            chapter_path=chapter_path,
            pages=page_results,
            cbz_path=cbz_path,
            total_processing_time=total_time
        )
    
    def _create_chapter_cbz(self, chapter_path: Path, page_results: List[ProcessingResult]) -> Optional[Path]:
        """Create CBZ file for the chapter."""
        try:
            # Get output directory for translated images
            translated_dir = self.config.paths.base_output_dir / "translated_chapter"
            chapter_translated_dir = translated_dir / chapter_path.name
            
            if not chapter_translated_dir.exists() or not any(chapter_translated_dir.iterdir()):
                logger.warning(f"No translated images found for chapter {chapter_path.name}")
                return None
            
            # Create CBZ output path
            cbz_output_dir = self.config.paths.base_output_dir / "cbz_output" / chapter_path.parent.name
            cbz_path = cbz_output_dir / f"{chapter_path.name}.cbz"
            
            # Create CBZ file
            return self.file_manager.create_cbz_archive(
                source_directory=chapter_translated_dir,
                output_path=cbz_path
            )
        
        except Exception as e:
            logger.error(f"Failed to create CBZ for chapter {chapter_path.name}: {e}")
            return None
    
    def process_manga_series(self, series_name: Optional[str] = None) -> List[ChapterResult]:
        """
        Process an entire manga series or all series in the input directory.
        
        Args:
            series_name: Specific series name to process (None = process all)
            
        Returns:
            List of chapter results
        """
        logger.info("Starting manga series processing")
        
        # Reset statistics
        self.stats = PipelineStats()
        
        chapter_results = []
        
        try:
            for chapter_path, image_files in self.file_manager.iterate_manga_structure(self.config.paths.base_input_dir):
                # Check for stop request
                if self._check_stop_and_return_early("manga series processing"):
                    break
                    
                # Filter by series name if specified
                if series_name and chapter_path.parent.name != series_name:
                    continue
                
                try:
                    result = self.process_chapter(chapter_path, image_files)
                    chapter_results.append(result)
                except Exception as e:
                    logger.error(f"Failed to process chapter {chapter_path}: {e}")
                    continue
            
            # Calculate final statistics
            if self.stats.total_pages > 0:
                self.stats.average_time_per_page = self.stats.total_processing_time / self.stats.total_pages
            
            logger.info(f"Manga processing completed: {len(chapter_results)} chapters processed")
            self._log_final_statistics()
            
            return chapter_results
        
        except Exception as e:
            logger.error(f"Manga series processing failed: {e}")
            raise MangaTranslationError(f"Series processing failed: {e}")
    
    def _log_final_statistics(self) -> None:
        """Log final processing statistics."""
        stats = self.stats
        
        logger.info("=== PROCESSING STATISTICS ===")
        logger.info(f"Total pages: {stats.total_pages}")
        logger.info(f"Successful pages: {stats.successful_pages}")
        logger.info(f"Failed pages: {stats.failed_pages}")
        logger.info(f"Success rate: {(stats.successful_pages / max(stats.total_pages, 1)) * 100:.1f}%")
        logger.info(f"Total processing time: {stats.total_processing_time:.2f}s")
        logger.info(f"Average time per page: {stats.average_time_per_page:.2f}s")
        logger.info(f"Total text regions: {stats.total_text_regions}")
        logger.info(f"Total text clusters: {stats.total_clusters}")
        logger.info("=============================")
    
    def get_statistics(self) -> PipelineStats:
        """Get current processing statistics."""
        return self.stats