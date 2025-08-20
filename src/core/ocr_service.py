"""
OCR Service with robust error handling and caching.
"""

import logging
import time
from typing import List, Optional, Tuple, Dict
from pathlib import Path
import hashlib
import pickle
from abc import ABC, abstractmethod

import numpy as np
from paddleocr import PaddleOCR
from shapely.geometry import Polygon
import networkx as nx

from ..config import OCRConfig
from ..models import TextRegion, TextCluster, OCRResultsDataFrame
from ..exceptions import OCRError, ValidationError


logger = logging.getLogger(__name__)


class OCRServiceInterface(ABC):
    """Interface for OCR services."""
    
    @abstractmethod
    def extract_text_regions(self, image: np.ndarray) -> List[TextRegion]:
        """Extract text regions from an image."""
        pass
    
    @abstractmethod
    def cluster_text_regions(self, regions: List[TextRegion], margin_factor: float = 0.2) -> List[TextCluster]:
        """Cluster related text regions together."""
        pass


class OCRService(OCRServiceInterface):
    """
    Professional OCR service with error handling, caching, and clustering.
    
    Features:
    - Automatic retry logic with exponential backoff
    - Result caching for performance
    - Robust text clustering using graph algorithms
    - Comprehensive logging and monitoring
    """
    
    def __init__(self, config: OCRConfig, enable_caching: bool = True, cache_dir: Optional[Path] = None):
        self.config = config
        self.enable_caching = enable_caching
        self.cache_dir = cache_dir or Path("temp/ocr_cache")
        self._ocr_engines = {}  # Cache des moteurs OCR par langue
        
        if enable_caching:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"OCRService initialized with config: {config}")
    
    def get_ocr_engine(self, lang: str = None) -> PaddleOCR:
        """Lazy initialization of OCR engine for specific language."""
        target_lang = lang or self.config.language
        
        if target_lang not in self._ocr_engines:
            try:
                self._ocr_engines[target_lang] = PaddleOCR(
                    use_doc_orientation_classify=self.config.use_doc_orientation_classify,
                    use_doc_unwarping=self.config.use_doc_unwarping,
                    use_textline_orientation=self.config.use_textline_orientation,
                    lang=target_lang
                )
                logger.info(f"OCR engine initialized successfully for language: {target_lang}")
            except Exception as e:
                logger.error(f"Failed to initialize OCR engine for {target_lang}: {e}")
                raise OCRError(f"OCR engine initialization failed for {target_lang}: {e}")
        
        return self._ocr_engines[target_lang]

    @property
    def ocr_engine(self) -> PaddleOCR:
        """Backward compatibility property."""
        return self.get_ocr_engine()
    
    def _evaluate_ocr_quality(self, results: List[List]) -> Dict[str, float]:
        """
        Évalue la qualité des résultats OCR pour déterminer si le bon modèle a été utilisé.
        
        Returns:
            Dict avec métriques de qualité: text_count, avg_confidence, total_chars
        """
        if not results:
            return {"text_count": 0, "avg_confidence": 0.0, "total_chars": 0}
        
        total_confidence = 0.0
        text_count = 0
        total_chars = 0
        
        for result in results:
            if len(result) >= 2 and result[1]:  # Vérifier qu'il y a du texte
                text = result[1][0] if isinstance(result[1], list) and result[1] else str(result[1])
                confidence = result[1][1] if isinstance(result[1], list) and len(result[1]) > 1 else 0.8
                
                if text and text.strip():
                    total_confidence += confidence
                    text_count += 1
                    total_chars += len(text.strip())
        
        avg_confidence = total_confidence / text_count if text_count > 0 else 0.0
        
        return {
            "text_count": text_count,
            "avg_confidence": avg_confidence,
            "total_chars": total_chars
        }
    
    def _detect_script_from_text(self, text: str) -> str:
        """Détecte le script principal d'un texte (réutilise la logique du image_processor)."""
        if not text or not text.strip():
            return 'latin'
        
        scripts = {'chinese': 0, 'japanese': 0, 'korean': 0, 'latin': 0}
        
        for char in text:
            code_point = ord(char)
            
            if (0x4E00 <= code_point <= 0x9FFF or 0x3400 <= code_point <= 0x4DBF or 0xF900 <= code_point <= 0xFAFF):
                scripts['chinese'] += 1
            elif (0x3040 <= code_point <= 0x309F or 0x30A0 <= code_point <= 0x30FF or 0xFF65 <= code_point <= 0xFF9F):
                scripts['japanese'] += 1
            elif (0xAC00 <= code_point <= 0xD7AF or 0x1100 <= code_point <= 0x11FF or 0x3130 <= code_point <= 0x318F):
                scripts['korean'] += 1
            elif (0x0020 <= code_point <= 0x007F or 0x00A0 <= code_point <= 0x00FF or 0x0100 <= code_point <= 0x017F):
                scripts['latin'] += 1
        
        max_script = max(scripts.keys(), key=lambda k: scripts[k])
        return max_script if scripts[max_script] > 0 else 'latin'
    
    def _auto_detect_best_ocr_model(self, image: np.ndarray) -> Tuple[str, List[TextRegion]]:
        """
        Détecte automatiquement le meilleur modèle OCR pour une image.
        
        Returns:
            Tuple (meilleur_modèle, régions_de_texte)
        """
        logger.info("🔍 Auto-détection du modèle OCR optimal...")
        
        best_model = None
        best_results = []
        best_score = 0.0
        
        models_to_try = self.config.fallback_models if self.config.fallback_models else ["fr", "ch", "japan", "korean", "en"]
        
        for model in models_to_try:
            try:
                logger.info(f"🧪 Test du modèle OCR: {model}")
                
                # Obtenir le moteur OCR pour ce modèle
                ocr_engine = self.get_ocr_engine(model)
                
                # Faire l'OCR
                try:
                    results = ocr_engine.ocr(image)
                except TypeError as e:
                    if 'cls' in str(e):
                        results = ocr_engine.ocr(image, cls=False)
                    else:
                        raise
                if not results or not results[0]:
                    continue
                
                # Évaluer la qualité
                quality = self._evaluate_ocr_quality(results[0])
                
                # Score composite : nombre de textes trouvés + confiance + longueur
                composite_score = (
                    quality["text_count"] * 2.0 +  # Priorité au nombre de textes détectés
                    quality["avg_confidence"] * 1.0 +
                    min(quality["total_chars"] / 100.0, 2.0)  # Bonus pour texte plus long (plafonné)
                )
                
                logger.info(f"   📊 {model}: {quality['text_count']} textes, confiance {quality['avg_confidence']:.2f}, score {composite_score:.2f}")
                
                if composite_score > best_score:
                    best_score = composite_score
                    best_model = model
                    best_results = results[0]
                    
            except Exception as e:
                logger.warning(f"Erreur avec le modèle {model}: {e}")
                continue
        
        if best_model:
            logger.info(f"✅ Meilleur modèle détecté: {best_model} (score: {best_score:.2f})")
            # Convertir les résultats en TextRegions
            regions = self._parse_ocr_results(best_results)
            return best_model, regions
        else:
            logger.warning("❌ Aucun modèle OCR n'a donné de résultats satisfaisants, utilisation du modèle par défaut")
            # Fallback vers le modèle français
            ocr_engine = self.get_ocr_engine("fr")
            results = ocr_engine.ocr(image, cls=False)
            regions = self._parse_ocr_results(results[0] if results and results[0] else [])
            return "fr", regions
    
    def _generate_cache_key(self, image: np.ndarray, lang: str = None) -> str:
        """Generate a unique cache key for an image and language."""
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        config_hash = hashlib.sha256(str(self.config).encode()).hexdigest()
        lang_hash = lang or self.config.language
        return f"{image_hash}_{config_hash}_{lang_hash}"
    
    def _load_from_cache(self, cache_key: str) -> Optional[List[TextRegion]]:
        """Load OCR results from cache."""
        if not self.enable_caching:
            return None
        
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    results = pickle.load(f)
                logger.debug(f"Loaded OCR results from cache: {cache_key}")
                return results
            except Exception as e:
                logger.warning(f"Failed to load cache file {cache_file}: {e}")
        
        return None
    
    def _save_to_cache(self, cache_key: str, results: List[TextRegion]) -> None:
        """Save OCR results to cache."""
        if not self.enable_caching:
            return
        
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(results, f)
            logger.debug(f"Saved OCR results to cache: {cache_key}")
        except Exception as e:
            logger.warning(f"Failed to save cache file {cache_file}: {e}")
    
    def _validate_image(self, image: np.ndarray) -> None:
        """Validate input image."""
        if not isinstance(image, np.ndarray):
            raise ValidationError("Image must be a numpy array")
        
        if image.ndim not in [2, 3]:
            raise ValidationError(f"Image must have 2 or 3 dimensions, got {image.ndim}")
        
        if image.size == 0:
            raise ValidationError("Image is empty")
        
        if image.ndim == 3 and image.shape[2] not in [1, 3, 4]:
            raise ValidationError(f"Image must have 1, 3, or 4 channels, got {image.shape[2]}")
    
    def _perform_ocr_attempt(self, image: np.ndarray):
        """Perform a single OCR attempt."""
        try:
            result = self.ocr_engine.ocr(image)
            logger.debug(f"Raw OCR result type: {type(result)}")
            
            # Return the raw result for parsing
            if result is None:
                return []
            return result
            
        except Exception as e:
            logger.error(f"OCR attempt failed: {e}")
            raise OCRError(f"OCR processing failed: {e}")
    
    def _parse_ocr_results(self, raw_results) -> List[TextRegion]:
        """Parse raw OCR results into TextRegion objects."""
        regions = []
        
        # Handle list format (traditional OCR results or new OCRResult objects)
        if isinstance(raw_results, list):
            for item in raw_results:
                try:
                    # Handle OCRResult objects (new paddlex format)
                    if hasattr(item, '__class__') and 'OCRResult' in str(type(item)):
                        logger.debug(f"Processing OCRResult object: {type(item)}")
                        
                        # Debug: List all available attributes and keys
                        available_attrs = [attr for attr in dir(item) if not attr.startswith('_')]
                        logger.debug(f"Available attributes in OCRResult: {available_attrs}")
                        
                        # Try to access as dictionary (seems to have dict methods)
                        try:
                            if hasattr(item, 'keys'):
                                keys = list(item.keys())
                                logger.debug(f"OCRResult keys: {keys}")
                                
                                # Try to access the known keys from previous logs
                                if 'rec_texts' in keys and 'rec_scores' in keys and 'rec_polys' in keys:
                                    texts = item['rec_texts']
                                    scores = item['rec_scores']
                                    polys = item['rec_polys']
                                else:
                                    logger.warning(f"OCRResult missing required keys. Available keys: {keys}")
                                    continue
                            else:
                                logger.warning(f"OCRResult object not dictionary-like")
                                continue
                        except Exception as e:
                            logger.warning(f"Failed to access OCRResult as dictionary: {e}")
                            continue
                        
                        if 'texts' in locals() and texts:
                            logger.info(f"Found {len(texts)} text regions in OCRResult")
                            logger.debug(f"First few texts: {texts[:3] if len(texts) >= 3 else texts}")
                            logger.debug(f"First few scores: {scores[:3] if len(scores) >= 3 else scores}")
                            logger.debug(f"Confidence threshold: {self.config.min_confidence_score}")
                            
                            for i, (text, score, poly) in enumerate(zip(texts, scores, polys)):
                                try:
                                    logger.debug(f"Processing text {i}: '{text}' with confidence {score}")
                                    
                                    if score >= self.config.min_confidence_score:
                                        # Convert numpy array polygon to list of tuples
                                        if hasattr(poly, 'shape') and poly.shape == (4, 2):
                                            polygon = [(float(poly[j][0]), float(poly[j][1])) for j in range(4)]
                                            
                                            regions.append(TextRegion(
                                                text=str(text).strip(),
                                                confidence=float(score),
                                                polygon=polygon
                                            ))
                                            logger.debug(f"Added text region: '{text}'")
                                        else:
                                            logger.warning(f"Invalid polygon format: {poly} (type: {type(poly)})")
                                    else:
                                        logger.debug(f"Filtered out low-confidence text: '{text}' (confidence: {score})")
                                
                                except Exception as e:
                                    logger.warning(f"Failed to parse text region {text}: {e}")
                                    continue
                        continue
                    
                    # Handle traditional format
                    elif isinstance(item, (list, tuple)) and len(item) == 2:
                        polygon_data, (text, confidence) = item
                        
                        # Validate polygon
                        if len(polygon_data) != 4:
                            logger.warning(f"Invalid polygon with {len(polygon_data)} points: {polygon_data}")
                            continue
                        
                        # Convert to tuple of (x, y) coordinates
                        polygon = [(float(point[0]), float(point[1])) for point in polygon_data]
                        
                        # Filter by confidence threshold
                        if confidence >= self.config.min_confidence_score:
                            regions.append(TextRegion(
                                text=str(text).strip(),
                                confidence=float(confidence),
                                polygon=polygon
                            ))
                        else:
                            logger.debug(f"Filtered out low-confidence text: '{text}' (confidence: {confidence})")
                    else:
                        logger.debug(f"Skipping non-standard OCR result: {type(item)}")
                        continue
                
                except Exception as e:
                    logger.debug(f"Skipping unparseable OCR result: {e}")
                    continue
        
        # Handle dictionary format (new PaddleOCR format)
        elif isinstance(raw_results, dict):
            logger.debug(f"Processing dictionary OCR result with keys: {list(raw_results.keys())}")
            
            if 'rec_texts' in raw_results and 'rec_scores' in raw_results and 'rec_polys' in raw_results:
                texts = raw_results['rec_texts']
                scores = raw_results['rec_scores']
                polys = raw_results['rec_polys']
                
                logger.info(f"Found {len(texts)} text regions in OCR results")
                logger.debug(f"First few texts: {texts[:3]}")
                logger.debug(f"First few scores: {scores[:3]}")
                logger.debug(f"Confidence threshold: {self.config.min_confidence_score}")
                
                for i, (text, score, poly) in enumerate(zip(texts, scores, polys)):
                    try:
                        logger.debug(f"Processing text {i}: '{text}' with confidence {score}")
                        
                        # Filter by confidence threshold
                        if score >= self.config.min_confidence_score:
                            # Convert numpy array polygon to list of tuples
                            if hasattr(poly, 'shape') and poly.shape == (4, 2):
                                # Numpy array format
                                polygon = [(float(poly[i][0]), float(poly[i][1])) for i in range(4)]
                                
                                regions.append(TextRegion(
                                    text=str(text).strip(),
                                    confidence=float(score),
                                    polygon=polygon
                                ))
                                logger.debug(f"Added text region: '{text}'")
                            elif isinstance(poly, list) and len(poly) >= 4:
                                # List format
                                polygon = [(float(point[0]), float(point[1])) for point in poly[:4]]
                                
                                regions.append(TextRegion(
                                    text=str(text).strip(),
                                    confidence=float(score),
                                    polygon=polygon
                                ))
                                logger.debug(f"Added text region: '{text}'")
                            else:
                                logger.warning(f"Invalid polygon format: {poly} (type: {type(poly)})")
                                continue
                        else:
                            logger.debug(f"Filtered out low-confidence text: '{text}' (confidence: {score})")
                    
                    except Exception as e:
                        logger.warning(f"Failed to parse text region {text}: {e}")
                        continue
                        
                logger.info(f"Successfully parsed {len(regions)} text regions")
            else:
                logger.warning(f"Unknown OCR dictionary format, missing required keys: {list(raw_results.keys())}")
        
        return regions
    
    def extract_text_regions(self, image: np.ndarray) -> List[TextRegion]:
        """
        Extract text regions from an image with retry logic and caching.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detected text regions
            
        Raises:
            OCRError: If OCR processing fails after all retries
            ValidationError: If input image is invalid
        """
        start_time = time.time()
        self._validate_image(image)
        
        # Check cache first
        cache_key = self._generate_cache_key(image)
        cached_results = self._load_from_cache(cache_key)
        if cached_results is not None:
            logger.info(f"Using cached OCR results for image (cache_key: {cache_key[:12]}...)")
            return cached_results
        
        last_exception = None
        
        # Auto-detection de script activée
        if self.config.auto_detect_script and self.config.language == "auto":
            logger.info("🔍 Mode auto-détection OCR activé")
            
            # Vérifier le cache pour l'auto-détection
            cache_key = self._generate_cache_key(image, "auto")
            cached_results = self._load_from_cache(cache_key)
            if cached_results is not None:
                logger.info(f"Using cached auto-detection OCR results")
                return cached_results
            
            # Effectuer l'auto-détection
            detected_model, regions = self._auto_detect_best_ocr_model(image)
            
            processing_time = time.time() - start_time
            logger.info(f"✅ Auto-détection terminée en {processing_time:.2f}s avec modèle {detected_model}")
            
            # Sauvegarder en cache
            self._save_to_cache(cache_key, regions)
            return regions
        
        # Mode classique avec langue spécifique
        target_lang = self.config.language if self.config.language != "auto" else "fr"
        
        # Retry logic with exponential backoff
        for attempt in range(1, self.config.max_attempts + 1):
            try:
                logger.info(f"OCR attempt {attempt}/{self.config.max_attempts} with model {target_lang}")
                
                # Utiliser le moteur OCR pour la langue spécifiée
                ocr_engine = self.get_ocr_engine(target_lang)
                try:
                    # Essayer avec le nouveau format API
                    raw_results = ocr_engine.ocr(image)
                except TypeError as e:
                    if 'cls' in str(e):
                        # Fallback pour ancienne API
                        raw_results = ocr_engine.ocr(image, cls=False)
                    else:
                        raise
                
                # Extraire les résultats de la première page
                if raw_results and raw_results[0]:
                    regions = self._parse_ocr_results(raw_results[0])
                else:
                    regions = []
                
                processing_time = time.time() - start_time
                
                if regions:
                    logger.info(f"OCR successful: {len(regions)} regions detected in {processing_time:.2f}s")
                    self._save_to_cache(cache_key, regions)
                    return regions
                else:
                    logger.warning(f"No text regions detected in attempt {attempt}")
                    if attempt < self.config.max_attempts:
                        wait_time = 2 ** (attempt - 1)  # Exponential backoff
                        logger.info(f"Waiting {wait_time}s before retry...")
                        time.sleep(wait_time)
            
            except Exception as e:
                last_exception = e
                logger.error(f"OCR attempt {attempt} failed: {e}")
                if attempt < self.config.max_attempts:
                    wait_time = 2 ** (attempt - 1)
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
        
        # All attempts failed
        error_msg = f"OCR failed after {self.config.max_attempts} attempts"
        if last_exception:
            error_msg += f". Last error: {last_exception}"
        
        logger.error(error_msg)
        # Return empty list instead of raising exception to allow graceful degradation
        return []
    
    def cluster_text_regions(self, regions: List[TextRegion], margin_factor: float = 0.2) -> List[TextCluster]:
        """
        Cluster related text regions using graph-based algorithm.
        
        Args:
            regions: List of text regions to cluster
            margin_factor: Factor to expand region boundaries for clustering
            
        Returns:
            List of text clusters
            
        Raises:
            ValidationError: If regions list is invalid
        """
        if not regions:
            logger.info("No text regions to cluster")
            return []
        
        logger.info(f"Clustering {len(regions)} text regions with margin factor {margin_factor}")
        
        try:
            # Convert regions to polygons and expand them
            polygons = []
            for region in regions:
                try:
                    poly = Polygon(region.polygon)
                    if not poly.is_valid:
                        poly = poly.buffer(0)  # Fix invalid polygons
                    
                    # Expand polygon proportionally to its size
                    size = poly.area ** 0.5
                    margin = size * margin_factor
                    expanded_poly = poly.buffer(margin)
                    polygons.append(expanded_poly)
                
                except Exception as e:
                    logger.warning(f"Failed to create polygon for region '{region.text}': {e}")
                    # Create a simple bounding box polygon as fallback
                    x_min, y_min, x_max, y_max = region.bounding_box
                    margin = min(x_max - x_min, y_max - y_min) * margin_factor
                    poly = Polygon([
                        (x_min - margin, y_min - margin),
                        (x_max + margin, y_min - margin),
                        (x_max + margin, y_max + margin),
                        (x_min - margin, y_max + margin)
                    ])
                    polygons.append(poly)
            
            # Build graph of intersecting polygons
            graph = nx.Graph()
            graph.add_nodes_from(range(len(polygons)))
            
            for i in range(len(polygons)):
                for j in range(i + 1, len(polygons)):
                    try:
                        if polygons[i].intersects(polygons[j]):
                            graph.add_edge(i, j)
                    except Exception as e:
                        logger.warning(f"Failed to check intersection between regions {i} and {j}: {e}")
            
            # Find connected components (clusters)
            connected_components = list(nx.connected_components(graph))
            
            # Create TextCluster objects
            clusters = []
            for cluster_id, component in enumerate(connected_components):
                cluster_regions = [regions[i] for i in component]
                clusters.append(TextCluster(cluster_id, cluster_regions))
            
            logger.info(f"Created {len(clusters)} text clusters")
            return clusters
        
        except Exception as e:
            logger.error(f"Text clustering failed: {e}")
            # Fallback: create individual clusters for each region
            logger.warning("Falling back to individual clusters")
            clusters = []
            for i, region in enumerate(regions):
                clusters.append(TextCluster(i, [region]))
            return clusters
    
    def process_image(self, image: np.ndarray, cluster_margin_factor: float = 0.2) -> List[TextCluster]:
        """
        Complete OCR processing: extract text regions and cluster them.
        
        Args:
            image: Input image as numpy array
            cluster_margin_factor: Factor for text clustering
            
        Returns:
            List of text clusters
        """
        start_time = time.time()
        
        try:
            # Extract text regions
            regions = self.extract_text_regions(image)
            
            if not regions:
                logger.warning("No text regions detected")
                return []
            
            # Cluster regions
            clusters = self.cluster_text_regions(regions, cluster_margin_factor)
            
            processing_time = time.time() - start_time
            logger.info(f"OCR processing completed in {processing_time:.2f}s: "
                       f"{len(regions)} regions -> {len(clusters)} clusters")
            
            return clusters
        
        except Exception as e:
            logger.error(f"OCR processing failed: {e}")
            raise