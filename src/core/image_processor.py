"""
Image processing service with robust error handling and optimization.
"""

import logging
import os
import re
import platform
from typing import Tuple, List, Optional, Union, Dict
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import ImageProcessingConfig
from ..models import TextCluster, TranslationResult
from ..exceptions import ImageProcessingError, ValidationError, FileSystemError


logger = logging.getLogger(__name__)


def detect_text_script(text: str) -> str:
    """
    Détecte le script principal d'un texte.
    
    Returns:
        Script name: 'latin', 'chinese', 'japanese', 'korean', 'arabic', 'cyrillic', etc.
    """
    if not text or not text.strip():
        return 'latin'
    
    # Compter les caractères par script
    scripts = {
        'chinese': 0,
        'japanese_hiragana': 0, 
        'japanese_katakana': 0,
        'korean': 0,
        'arabic': 0,
        'cyrillic': 0,
        'latin': 0
    }
    
    for char in text:
        code_point = ord(char)
        
        # Chinois (CJK Unified Ideographs)
        if (0x4E00 <= code_point <= 0x9FFF or        # CJK Unified Ideographs
            0x3400 <= code_point <= 0x4DBF or        # CJK Extension A
            0xF900 <= code_point <= 0xFAFF):         # CJK Compatibility Ideographs
            scripts['chinese'] += 1
            
        # Japonais Hiragana
        elif 0x3040 <= code_point <= 0x309F:
            scripts['japanese_hiragana'] += 1
            
        # Japonais Katakana
        elif (0x30A0 <= code_point <= 0x30FF or     # Katakana
              0xFF65 <= code_point <= 0xFF9F):       # Half-width Katakana
            scripts['japanese_katakana'] += 1
            
        # Coréen (Hangul)
        elif (0xAC00 <= code_point <= 0xD7AF or     # Hangul Syllables
              0x1100 <= code_point <= 0x11FF or     # Hangul Jamo
              0x3130 <= code_point <= 0x318F):      # Hangul Compatibility Jamo
            scripts['korean'] += 1
            
        # Arabe
        elif (0x0600 <= code_point <= 0x06FF or     # Arabic
              0x0750 <= code_point <= 0x077F or     # Arabic Supplement
              0xFB50 <= code_point <= 0xFDFF or     # Arabic Presentation Forms-A
              0xFE70 <= code_point <= 0xFEFF):      # Arabic Presentation Forms-B
            scripts['arabic'] += 1
            
        # Cyrillique
        elif (0x0400 <= code_point <= 0x04FF or     # Cyrillic
              0x0500 <= code_point <= 0x052F):      # Cyrillic Supplement
            scripts['cyrillic'] += 1
            
        # Latin (et autres caractères de base)
        elif (0x0020 <= code_point <= 0x007F or     # Basic Latin
              0x00A0 <= code_point <= 0x00FF or     # Latin-1 Supplement
              0x0100 <= code_point <= 0x017F or     # Latin Extended-A
              0x0180 <= code_point <= 0x024F):      # Latin Extended-B
            scripts['latin'] += 1
    
    # Trouver le script majoritaire
    if scripts['chinese'] > 0:
        return 'chinese'
    elif scripts['japanese_hiragana'] > 0 or scripts['japanese_katakana'] > 0:
        return 'japanese'  
    elif scripts['korean'] > 0:
        return 'korean'
    elif scripts['arabic'] > 0:
        return 'arabic'
    elif scripts['cyrillic'] > 0:
        return 'cyrillic'
    else:
        return 'latin'


def get_system_font_for_script(script: str, size: int, fallback_path: Optional[str] = None) -> ImageFont.FreeTypeFont:
    """
    Obtient une police système appropriée pour un script donné.
    
    Args:
        script: Script détecté ('latin', 'chinese', 'japanese', 'korean', etc.)
        size: Taille de police
        fallback_path: Chemin vers la police de fallback par défaut
        
    Returns:
        Police chargée
    """
    system = platform.system()
    font_paths = []
    
    # Polices selon le script et le système
    if script == 'chinese':
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/simsun.ttc",     # SimSun
                "C:/Windows/Fonts/simhei.ttf",     # SimHei  
                "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei
                "C:/Windows/Fonts/simkai.ttf",     # KaiTi
            ]
        elif system == "Darwin":  # macOS
            font_paths = [
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
            ]
        else:  # Linux
            font_paths = [
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            ]
            
    elif script == 'japanese':
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/msgothic.ttc",   # MS Gothic
                "C:/Windows/Fonts/msmincho.ttc",   # MS Mincho
                "C:/Windows/Fonts/meiryo.ttc",     # Meiryo
            ]
        elif system == "Darwin":
            font_paths = [
                "/System/Library/Fonts/Hiragino Sans.ttc",
                "/System/Library/Fonts/Hiragino Mincho ProN.ttc",
            ]
        else:
            font_paths = [
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            ]
            
    elif script == 'korean':
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/malgun.ttf",     # Malgun Gothic
                "C:/Windows/Fonts/gulim.ttc",      # Gulim
            ]
        elif system == "Darwin":
            font_paths = [
                "/System/Library/Fonts/Apple SD Gothic Neo.ttc",
            ]
        else:
            font_paths = [
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            ]
            
    elif script == 'arabic':
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/tahoma.ttf",
                "C:/Windows/Fonts/arial.ttf",
            ]
        elif system == "Darwin":
            font_paths = [
                "/System/Library/Fonts/Geeza Pro.ttc",
            ]
        else:
            font_paths = [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
            
    elif script == 'cyrillic':
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/calibri.ttf",
            ]
        elif system == "Darwin":
            font_paths = [
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        else:
            font_paths = [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
    
    # Pour latin ou si pas de police spécifique trouvée, essayer la police personnalisée d'abord
    if script == 'latin' and fallback_path:
        font_paths.insert(0, fallback_path)
    
    # Fallbacks universels
    if system == "Windows":
        font_paths.extend([
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
        ])
    elif system == "Darwin":
        font_paths.extend([
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Arial.ttf",
        ])
    else:
        font_paths.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ])
    
    # Essayer de charger les polices dans l'ordre
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, size)
                logger.debug(f"Loaded {script} font: {font_path} at size {size}")
                return font
            except Exception as e:
                logger.debug(f"Failed to load font {font_path}: {e}")
                continue
    
    # Fallback final vers la police par défaut
    logger.warning(f"No suitable {script} font found, using default")
    return ImageFont.load_default()


class ImageProcessor:
    """
    Professional image processing service for manga translation.
    
    Features:
    - Robust image loading with format validation
    - Automatic image resizing and optimization
    - High-quality text rendering with proper font handling
    - Safe file operations with error handling
    - Memory-efficient processing
    """
    
    def __init__(self, config: ImageProcessingConfig):
        self.config = config
        logger.info("ImageProcessor initialized")
    
    def _validate_image_path(self, image_path: Union[str, Path]) -> Path:
        """Validate and normalize image path."""
        path = Path(image_path)
        
        if not path.exists():
            raise FileSystemError(f"Image file does not exist: {path}")
        
        if not path.is_file():
            raise FileSystemError(f"Path is not a file: {path}")
        
        # Check file extension
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}
        if path.suffix.lower() not in valid_extensions:
            raise ValidationError(f"Unsupported image format: {path.suffix}")
        
        return path
    
    def _validate_output_path(self, output_path: Union[str, Path]) -> Path:
        """Validate and prepare output path."""
        path = Path(output_path)
        
        # Create parent directories if they don't exist
        path.parent.mkdir(parents=True, exist_ok=True)
        
        return path
    
    def load_image_as_numpy(self, image_path: Union[str, Path], max_size: Optional[int] = None) -> Tuple[np.ndarray, float]:
        """
        Load image as numpy array with optional resizing.
        
        Args:
            image_path: Path to the image file
            max_size: Maximum size for the largest dimension (None = no resize)
            
        Returns:
            Tuple of (image array, scale factor)
            
        Raises:
            ImageProcessingError: If image loading fails
            ValidationError: If image path is invalid
        """
        image_path = self._validate_image_path(image_path)
        
        try:
            with Image.open(image_path) as img:
                # Convert to RGB for consistency
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                original_size = img.size
                scale_factor = 1.0
                
                # Resize if max_size is specified
                if max_size is not None and max_size > 0:
                    w, h = img.size
                    scale = min(max_size / w, max_size / h, 1.0)
                    
                    if scale < 1.0:
                        new_size = (int(w * scale), int(h * scale))
                        img = img.resize(new_size, Image.Resampling.LANCZOS)
                        scale_factor = 1.0 / scale  # Factor to convert back to original coordinates
                        logger.debug(f"Resized image from {original_size} to {new_size}")
                
                img_array = np.array(img, dtype=np.uint8)
                logger.debug(f"Loaded image: {image_path} (shape: {img_array.shape})")
                
                return img_array, scale_factor
        
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise ImageProcessingError(f"Failed to load image: {e}")
    
    def save_text_region_crops(self, image: np.ndarray, clusters: List[TextCluster], 
                              output_dir: Union[str, Path], scale: float = 1.0) -> List[Path]:
        """
        Save cropped regions for each text cluster.
        
        Args:
            image: Source image as numpy array
            clusters: List of text clusters to crop
            output_dir: Directory to save crops
            scale: Scale factor for enlarging/reducing crops
            
        Returns:
            List of paths to saved crop files
            
        Raises:
            ImageProcessingError: If crop saving fails
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not clusters:
            logger.warning("No clusters provided for cropping")
            return []
        
        try:
            pil_image = Image.fromarray(image)
            saved_files = []
            
            for cluster in clusters:
                try:
                    x_min, y_min, x_max, y_max = cluster.bounding_box
                    
                    # Calculate scaled crop area centered on the original
                    center_x = (x_min + x_max) / 2
                    center_y = (y_min + y_max) / 2
                    width = (x_max - x_min) * scale
                    height = (y_max - y_min) * scale
                    
                    # Calculate new bounds with clipping
                    new_x_min = max(0, center_x - width / 2)
                    new_y_min = max(0, center_y - height / 2)
                    new_x_max = min(pil_image.width, center_x + width / 2)
                    new_y_max = min(pil_image.height, center_y + height / 2)
                    
                    # Crop the image
                    crop_box = (int(new_x_min), int(new_y_min), int(new_x_max), int(new_y_max))
                    cropped = pil_image.crop(crop_box)
                    
                    # Save the crop
                    output_file = output_dir / f"cluster_{cluster.cluster_id}.png"
                    cropped.save(output_file, "PNG")
                    saved_files.append(output_file)
                    
                    logger.debug(f"Saved crop for cluster {cluster.cluster_id}: {output_file}")
                
                except Exception as e:
                    logger.error(f"Failed to save crop for cluster {cluster.cluster_id}: {e}")
                    continue
            
            logger.info(f"Saved {len(saved_files)} text region crops to {output_dir}")
            return saved_files
        
        except Exception as e:
            logger.error(f"Failed to save text region crops: {e}")
            raise ImageProcessingError(f"Crop saving failed: {e}")
    
    def get_image_size(self, image_path: Union[str, Path]) -> Tuple[int, int]:
        """
        Get image dimensions.
        
        Args:
            image_path: Path to the image
            
        Returns:
            Tuple of (width, height)
        """
        image_path = self._validate_image_path(image_path)
        
        try:
            with Image.open(image_path) as img:
                return img.size
        except Exception as e:
            logger.error(f"Failed to get image size for {image_path}: {e}")
            raise ImageProcessingError(f"Failed to get image size: {e}")
    
    def calculate_average_brightness(self, image_path: Union[str, Path]) -> float:
        """
        Calculate average brightness of an image (0 = black, 255 = white).
        
        Args:
            image_path: Path to the image
            
        Returns:
            Average brightness value
        """
        image_path = self._validate_image_path(image_path)
        
        try:
            with Image.open(image_path) as img:
                # Convert to grayscale
                grayscale = img.convert('L')
                img_array = np.array(grayscale, dtype=np.float32)
                return float(img_array.mean())
        
        except Exception as e:
            logger.error(f"Failed to calculate brightness for {image_path}: {e}")
            raise ImageProcessingError(f"Brightness calculation failed: {e}")
    
    def create_solid_color_image(self, width: int, height: int, color: Tuple[int, int, int], 
                                output_path: Union[str, Path]) -> Path:
        """
        Create and save a solid color image.
        
        Args:
            width: Image width
            height: Image height  
            color: RGB color tuple
            output_path: Path to save the image
            
        Returns:
            Path to the saved image
        """
        if width <= 0 or height <= 0:
            raise ValidationError(f"Invalid image dimensions: {width}x{height}")
        
        output_path = self._validate_output_path(output_path)
        
        try:
            img = Image.new("RGB", (width, height), color)
            img.save(output_path, "PNG")
            logger.debug(f"Created solid color image: {output_path} ({width}x{height}, color={color})")
            return output_path
        
        except Exception as e:
            logger.error(f"Failed to create solid color image: {e}")
            raise ImageProcessingError(f"Solid color image creation failed: {e}")
    
    def extract_text_region_crops(self, image: np.ndarray, clusters: List[TextCluster], 
                              scale: float = 1.0) -> List[np.ndarray]:
        """
        Extract cropped regions for each text cluster and return them in memory.
        
        Args:
            image: Source image as numpy array
            clusters: List of text clusters to crop
            scale: Scale factor for enlarging/reducing crops
            
        Returns:
            List of cropped images as numpy arrays
            
        Raises:
            ImageProcessingError: If crop extraction fails
        """
        if not clusters:
            logger.warning("No clusters provided for cropping")
            return []
        
        try:
            pil_image = Image.fromarray(image)
            cropped_images = []
            
            for cluster in clusters:
                try:
                    # Get crop box with scaling
                    x1, y1, x2, y2 = cluster.bounding_box
                    
                    if scale != 1.0:
                        width, height = x2 - x1, y2 - y1
                        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                        new_width, new_height = int(width * scale), int(height * scale)
                        x1 = max(0, center_x - new_width // 2)
                        y1 = max(0, center_y - new_height // 2)
                        x2 = min(pil_image.width, center_x + new_width // 2)
                        y2 = min(pil_image.height, center_y + new_height // 2)
                    
                    # Extract crop and convert to numpy array
                    crop = pil_image.crop((x1, y1, x2, y2))
                    crop_array = np.array(crop)
                    cropped_images.append(crop_array)
                    
                except Exception as e:
                    logger.error(f"Failed to extract crop for cluster: {e}")
                    continue
            
            logger.debug(f"Extracted {len(cropped_images)} text region crops in memory")
            return cropped_images
        
        except Exception as e:
            logger.error(f"Failed to extract text crops: {e}")
            raise ImageProcessingError(f"Text crop extraction failed: {e}")

    def generate_text_removal_patches_memory(self, cropped_images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Generate solid color patches to replace text regions (in memory).
        
        Args:
            cropped_images: List of cropped text regions as numpy arrays
            
        Returns:
            List of patch images as numpy arrays
        """
        patch_images = []
        
        for crop_array in cropped_images:
            try:
                height, width = crop_array.shape[:2]
                brightness = np.mean(crop_array)
                
                # Choose color based on brightness (white for light backgrounds, black for dark)
                color = 255 if brightness > 127 else 0
                
                # Create solid color patch
                if len(crop_array.shape) == 3:  # RGB
                    patch = np.full((height, width, 3), color, dtype=np.uint8)
                else:  # Grayscale
                    patch = np.full((height, width), color, dtype=np.uint8)
                
                patch_images.append(patch)
            
            except Exception as e:
                logger.error(f"Failed to create patch for crop: {e}")
                continue
        
        logger.debug(f"Generated {len(patch_images)} text removal patches in memory")
        return patch_images

    def generate_text_overlays_memory(self, patch_images: List[np.ndarray], clusters: List[TextCluster], 
                                    translations: Dict[int, TranslationResult], font_path: Union[str, Path],
                                    font_size: int = 20, margin: int = 5) -> List[np.ndarray]:
        """
        Generate text overlay images in memory.
        
        Args:
            patch_images: List of patch images as numpy arrays
            clusters: List of text clusters
            translations: Dictionary of translations indexed by cluster ID
            font_path: Path to font file
            font_size: Font size for text
            margin: Margin around text
            
        Returns:
            List of overlay images as numpy arrays
        """
        overlay_images = []
        
        for i, (patch_array, cluster) in enumerate(zip(patch_images, clusters)):
            try:
                # Get translation text
                translation = translations.get(cluster.cluster_id)
                if not translation:
                    logger.warning(f"No translation found for cluster {cluster.cluster_id}")
                    # Return original patch as fallback
                    overlay_images.append(patch_array.copy())
                    continue
                
                text = translation.translated_text
                print(f"🔤 DESSIN DU TEXTE CLUSTER {cluster.cluster_id}: '{text}'")
                
                # Determine text color based on patch brightness
                brightness = np.mean(patch_array)
                # COULEUR DE TEST VISIBLE : ROUGE VIF
                text_color = (255, 0, 0)  # Rouge vif pour test
                # text_color = (0, 0, 0) if brightness > 127 else (255, 255, 255)
                print(f"🎨 COULEUR ROUGE TEST: {text_color} (brightness: {brightness:.1f})")
                
                # Draw text on patch using PIL
                overlay_image = self._draw_text_on_array(
                    image_array=patch_array,
                    text=text,
                    font_path=font_path,
                    font_size=font_size,
                    margin=margin,
                    text_color=text_color
                )
                
                overlay_images.append(overlay_image)
            
            except Exception as e:
                logger.error(f"Failed to generate overlay for cluster {cluster.cluster_id}: {e}")
                # Return original patch as fallback
                overlay_images.append(patch_array.copy())
                continue
        
        logger.debug(f"Generated {len(overlay_images)} text overlays in memory")
        return overlay_images

    def _draw_text_on_array(self, image_array: np.ndarray, text: str, font_path: Union[str, Path],
                           font_size: int, margin: int, text_color: tuple) -> np.ndarray:
        """
        Draw text on a numpy array image.
        
        Args:
            image_array: Image as numpy array
            text: Text to draw
            font_path: Path to font file
            font_size: Font size
            margin: Margin around text
            text_color: RGB color tuple for text
            
        Returns:
            Image with text drawn as numpy array
        """
        try:
            # Convert to PIL Image
            pil_image = Image.fromarray(image_array)
            draw = ImageDraw.Draw(pil_image)
            
            # Load font based on text script
            script = detect_text_script(text)
            font = get_system_font_for_script(script, font_size, str(font_path))
            logger.debug(f"Loaded {script} font with size {font_size}")
            
            # Get image dimensions
            img_width, img_height = pil_image.size
            logger.debug(f"Image dimensions: {img_width}x{img_height}")
            
            # Calculate text size and position for centering
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            logger.debug(f"Text dimensions: {text_width}x{text_height}")
            
            # Center the text
            x = (img_width - text_width) // 2
            y = (img_height - text_height) // 2
            
            # Ensure text fits within margins
            x = max(margin, min(x, img_width - text_width - margin))
            y = max(margin, min(y, img_height - text_height - margin))
            logger.debug(f"Text will be positioned at ({x}, {y})")
            
            # Draw text
            draw.text((x, y), text, fill=text_color, font=font)
            print(f"✍️ TEXTE DESSINÉ à ({x}, {y}) couleur {text_color}: '{text}'")
            
            # Convert back to numpy array
            return np.array(pil_image)
        
        except Exception as e:
            logger.error(f"Failed to draw text on image: {e}")
            return image_array.copy()  # Return original if failed

    def composite_final_image_memory(self, original_image: np.ndarray, clusters: List[TextCluster], 
                                   overlay_images: List[np.ndarray], translations: Dict[int, TranslationResult]) -> np.ndarray:
        """
        Composite overlay images onto the original image in memory.
        
        Args:
            original_image: Original manga page as numpy array
            clusters: List of text clusters with position info
            overlay_images: List of overlay images as numpy arrays
            
        Returns:
            Final composited image as numpy array
        """
        try:
            # Work with a copy of the original
            result_image = original_image.copy()
            pil_result = Image.fromarray(result_image)
            
            # ÉTAPE 1: D'abord masquer/supprimer le texte original avec couleur adaptée
            print("🗑️  SUPPRESSION DU TEXTE ORIGINAL")
            for cluster in clusters:
                x1, y1, x2, y2 = cluster.bounding_box
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Analyser la couleur moyenne de la région pour choisir le fond
                region_avg = self._calculate_region_average_grayscale(original_image, x1, y1, x2, y2)
                bg_color = (255, 255, 255) if region_avg > 127 else (0, 0, 0)  # Blanc ou noir
                
                # Créer un rectangle de couleur adaptée pour masquer le texte original
                from PIL import ImageDraw
                draw = ImageDraw.Draw(pil_result)
                draw.rectangle([x1, y1, x2, y2], fill=bg_color)
                print(f"   Masqué région cluster {cluster.cluster_id}: couleur {bg_color} (avg: {region_avg:.1f})")
            
            # ÉTAPE 2: Maintenant dessiner le texte traduit directement sur l'image
            print("✍️  AJOUT DU TEXTE TRADUIT")  
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(pil_result)
            
            for cluster, overlay_array in zip(clusters, overlay_images):
                try:
                    print(f"🔧 AJOUT TEXTE CLUSTER {cluster.cluster_id}")
                    
                    # Get translation text
                    # On récupère le texte depuis les overlays ou on peut le re-récupérer des translations
                    x1, y1, x2, y2 = cluster.bounding_box
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Récupérer la traduction réelle
                    translation = translations.get(cluster.cluster_id)
                    if not translation:
                        print(f"   ❌ Pas de traduction pour cluster {cluster.cluster_id}")
                        continue
                        
                    text = translation.translated_text
                    print(f"   📝 Texte à dessiner: '{text}'")
                    
                    # Load font based on text script
                    script = detect_text_script(text)
                    print(f"   🔤 Script détecté: {script} pour '{text[:30]}{'...' if len(text) > 30 else ''}'")
                    
                    font = get_system_font_for_script(
                        script, 
                        60, 
                        "inputs/fonts/Komika Text-FontZillion/Fonts/komtxtb_.ttf"
                    )
                    
                    # Calculer le centre de la région
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # Déterminer la couleur du texte selon la couleur de fond
                    region_width = x2 - x1
                    region_height = y2 - y1
                    
                    # Analyser la région après masquage pour choisir la couleur de texte
                    region_avg = self._calculate_region_average_grayscale_from_pil(pil_result, x1, y1, x2, y2)
                    text_color = (0, 0, 0) if region_avg > 127 else (255, 255, 255)  # Noir sur fond clair, blanc sur fond sombre
                    print(f"   Couleur texte: {text_color} (fond avg: {region_avg:.1f})")
                    
                    # Dessiner le texte avec adaptation automatique de taille et centrage parfait
                    try:
                        result = self._draw_fitted_text_on_region(
                            draw, text, x1, y1, region_width, region_height, text_color
                        )
                        print(f"   ✅ Texte parfaitement ajusté: taille {result['font_size']}, {len(result['lines'])} lignes")
                    except Exception as e:
                        print(f"   ❌ Erreur dessin ajusté: {e}")
                        # Fallback avec texte simple
                        simple_text = text[:15] + "..." if len(text) > 15 else text
                        draw.text((center_x, center_y), simple_text, fill=(0, 0, 0), font=ImageFont.load_default(), anchor="mm")
                    
                except Exception as e:
                    logger.error(f"Failed to composite overlay for cluster {cluster.cluster_id}: {e}")
                    continue
            
            # Convert back to numpy array
            final_result = np.array(pil_result)
            logger.debug("Successfully composited final image in memory")
            return final_result
        
        except Exception as e:
            logger.error(f"Failed to composite final image: {e}")
            return original_image.copy()  # Return original if failed
    
    def _draw_fitted_text_on_region(self, draw: ImageDraw.Draw, text: str, x: int, y: int, 
                                   width: int, height: int, fill_color: tuple, 
                                   margin: int = 5, min_font_size: int = 8, 
                                   initial_font_size: int = 100, line_spacing_percent: float = -20.0) -> dict:
        """
        Dessine du texte parfaitement centré et ajusté dans une région donnée.
        Adapté de votre fonction draw_centered_text.
        
        Args:
            draw: Objet ImageDraw
            text: Texte à dessiner
            x, y: Coordonnées du coin supérieur gauche de la région
            width, height: Dimensions de la région
            fill_color: Couleur du texte
            margin: Marge interne
            min_font_size: Taille minimale de police
            initial_font_size: Taille de départ (sera réduite si nécessaire)
            line_spacing_percent: Espacement entre lignes en %
            
        Returns:
            Dict avec infos sur le rendu (font_size, lines, etc.)
        """
        # Zone disponible
        max_width = max(1, width - 2 * margin)
        max_height = max(1, height - 2 * margin)
        
        def split_text_lines_for_font(font):
            """Retourne la liste de lignes adaptées à max_width, en cassant les mots si besoin."""
            lines = []
            for para in text.split("\n"):
                words = para.split()
                if not words:
                    lines.append("")  # ligne vide
                    continue
                
                current = ""
                for word in words:
                    candidate = current + (" " if current else "") + word
                    bbox = draw.textbbox((0,0), candidate, font=font)
                    w = bbox[2] - bbox[0]
                    
                    if w <= max_width:
                        current = candidate
                    else:
                        # si current non vide -> pousser current puis start with word (or break word)
                        if current:
                            lines.append(current)
                        
                        # now handle word which might be too long by itself
                        # if word alone is too wide, break by characters
                        single_bbox = draw.textbbox((0,0), word, font=font)
                        single_w = single_bbox[2] - single_bbox[0]
                        
                        if single_w <= max_width:
                            current = word
                        else:
                            # break word into chunks of characters
                            chunk = ""
                            for ch in word:
                                test_chunk = chunk + ch
                                bbox_ch = draw.textbbox((0,0), test_chunk, font=font)
                                if bbox_ch[2] - bbox_ch[0] <= max_width:
                                    chunk = test_chunk
                                else:
                                    if chunk:
                                        lines.append(chunk)
                                    chunk = ch
                            current = chunk
                
                if current:
                    lines.append(current)
            
            return lines

        def calculate_line_metrics(font):
            """Calcule les métriques de ligne avec l'interligne personnalisé."""
            try:
                ascent, descent = font.getmetrics()
                base_line_height = ascent + descent
            except Exception:
                # fallback : bbox of "Ay"
                bbox_ay = draw.textbbox((0,0), "Ay", font=font)
                base_line_height = bbox_ay[3] - bbox_ay[1]
            
            # Calcul de l'interligne en fonction du pourcentage
            line_spacing = int(base_line_height * (line_spacing_percent / 100.0))
            total_line_height = base_line_height + line_spacing
            
            return base_line_height, line_spacing, total_line_height

        # Essayer les tailles à partir de initial_font_size (descendre si nécessaire)
        chosen_font = None
        chosen_lines = None
        chosen_line_height = None
        chosen_base_height = None
        chosen_spacing = None

        # Détection du script et sélection de la police appropriée
        script = detect_text_script(text)
        fallback_font_path = "inputs/fonts/Komika Text-FontZillion/Fonts/komtxtb_.ttf"
        
        size = initial_font_size
        
        while size >= min_font_size:
            # Utiliser la fonction de détection de script pour choisir la police
            font = get_system_font_for_script(script, size, fallback_font_path)

            lines = split_text_lines_for_font(font)
            if not lines:
                # rien à écrire -> ok
                chosen_font = font
                chosen_lines = [""]
                chosen_base_height, chosen_spacing, chosen_line_height = calculate_line_metrics(font)
                break

            # Calcul des métriques avec interligne personnalisé
            base_height, spacing, line_height = calculate_line_metrics(font)
            
            # Hauteur totale : on compte (n-1) interlignes pour n lignes
            if len(lines) > 1:
                total_height = len(lines) * base_height + (len(lines) - 1) * spacing
            else:
                total_height = base_height

            # largeur maximale réelle
            max_line_w = 0
            for ln in lines:
                bbox_ln = draw.textbbox((0,0), ln, font=font)
                w_ln = bbox_ln[2] - bbox_ln[0]
                if w_ln > max_line_w:
                    max_line_w = w_ln

            # vérifier si tout rentre
            if total_height <= max_height and max_line_w <= max_width:
                chosen_font = font
                chosen_lines = lines
                chosen_line_height = line_height
                chosen_base_height = base_height
                chosen_spacing = spacing
                break

            size -= 1

        # Si aucune taille convenable trouvée -> utiliser min_font_size
        if chosen_font is None:
            chosen_font = get_system_font_for_script(script, max(min_font_size, 8), fallback_font_path)
            chosen_lines = split_text_lines_for_font(chosen_font)
            chosen_base_height, chosen_spacing, chosen_line_height = calculate_line_metrics(chosen_font)

        # Calculer origine (avec marges) pour centrer verticalement
        if len(chosen_lines) > 1:
            total_text_height = len(chosen_lines) * chosen_base_height + (len(chosen_lines) - 1) * chosen_spacing
        else:
            total_text_height = chosen_base_height if chosen_lines else 0
        
        y_start = y + margin + (max_height - total_text_height) // 2

        # Dessiner ligne par ligne, centrée horizontalement dans la zone
        y_pos = int(y_start)
        for i, ln in enumerate(chosen_lines):
            bbox_ln = draw.textbbox((0,0), ln, font=chosen_font)
            w_ln = bbox_ln[2] - bbox_ln[0]
            x_pos = x + margin + (max_width - w_ln) // 2
            
            draw.text((int(x_pos), int(y_pos)), ln, font=chosen_font, fill=fill_color)
            
            # Pour la ligne suivante, ajouter hauteur de base + espacement
            if i < len(chosen_lines) - 1:
                y_pos += chosen_base_height + chosen_spacing

        return {
            "font_size": getattr(chosen_font, 'size', min_font_size), 
            "lines": chosen_lines, 
            "base_line_height": chosen_base_height,
            "line_spacing": chosen_spacing,
            "total_line_height": chosen_line_height,
            "line_spacing_percent": line_spacing_percent
        }
    
    def _calculate_region_average_grayscale(self, image_array: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        """
        Calcule la moyenne de gris d'une région dans un tableau numpy.
        Adapté de votre fonction average_grayscale.
        
        Args:
            image_array: Image en tableau numpy (H, W, C)
            x1, y1, x2, y2: Coordonnées de la région
            
        Returns:
            Valeur moyenne de gris (0 = noir, 255 = blanc)
        """
        try:
            # S'assurer que les coordonnées sont dans les limites
            h, w = image_array.shape[:2]
            x1 = max(0, min(x1, w-1))
            x2 = max(x1+1, min(x2, w))
            y1 = max(0, min(y1, h-1))
            y2 = max(y1+1, min(y2, h))
            
            # Extraire la région
            region = image_array[y1:y2, x1:x2]
            
            # Convertir en niveaux de gris si nécessaire
            if len(region.shape) == 3:
                # RGB to grayscale: 0.299*R + 0.587*G + 0.114*B
                region_gray = 0.299 * region[:,:,0] + 0.587 * region[:,:,1] + 0.114 * region[:,:,2]
            else:
                region_gray = region
            
            # Calculer la moyenne
            return float(region_gray.mean())
        except Exception as e:
            logger.error(f"Error calculating region grayscale: {e}")
            return 127.0  # Valeur neutre en cas d'erreur
    
    def _calculate_region_average_grayscale_from_pil(self, pil_image: Image.Image, x1: int, y1: int, x2: int, y2: int) -> float:
        """
        Calcule la moyenne de gris d'une région dans une image PIL.
        
        Args:
            pil_image: Image PIL
            x1, y1, x2, y2: Coordonnées de la région
            
        Returns:
            Valeur moyenne de gris (0 = noir, 255 = blanc)
        """
        try:
            # S'assurer que les coordonnées sont dans les limites
            w, h = pil_image.size
            x1 = max(0, min(x1, w-1))
            x2 = max(x1+1, min(x2, w))
            y1 = max(0, min(y1, h-1))
            y2 = max(y1+1, min(y2, h))
            
            # Extraire la région et convertir en niveaux de gris
            region = pil_image.crop((x1, y1, x2, y2)).convert("L")
            
            # Convertir en numpy et calculer la moyenne
            region_array = np.array(region, dtype=np.float32)
            return float(region_array.mean())
        except Exception as e:
            logger.error(f"Error calculating PIL region grayscale: {e}")
            return 127.0  # Valeur neutre en cas d'erreur

    def generate_text_removal_patches(self, crop_paths: List[Path], output_dir: Union[str, Path]) -> List[Path]:
        """
        Generate solid color patches to replace text regions.
        
        Args:
            crop_paths: Paths to text region crops
            output_dir: Directory to save patches
            
        Returns:
            List of paths to generated patches
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        patch_files = []
        
        for crop_path in crop_paths:
            try:
                # Get image size and brightness
                width, height = self.get_image_size(crop_path)
                brightness = self.calculate_average_brightness(crop_path)
                
                # Choose color based on brightness (white for light backgrounds, black for dark)
                color = (255, 255, 255) if brightness > 127 else (0, 0, 0)
                
                # Create patch with the same filename
                patch_path = output_dir / crop_path.name
                self.create_solid_color_image(width, height, color, patch_path)
                patch_files.append(patch_path)
            
            except Exception as e:
                logger.error(f"Failed to create patch for {crop_path}: {e}")
                continue
        
        logger.info(f"Generated {len(patch_files)} text removal patches")
        return patch_files
    
    def _find_optimal_font_size(self, text: str, max_width: int, max_height: int, 
                               font_path: Path, initial_size: int, min_size: int = 8) -> Tuple[ImageFont.FreeTypeFont, List[str]]:
        """Find the optimal font size and text layout for given constraints."""
        # Create a dummy image for text measurement
        dummy_img = Image.new('RGB', (1, 1))
        draw = ImageDraw.Draw(dummy_img)
        
        current_size = initial_size
        
        # Détection du script pour choisir la bonne police
        script = detect_text_script(text)
        
        while current_size >= min_size:
            # Utiliser la fonction de détection de script
            font = get_system_font_for_script(script, current_size, str(font_path))
            
            # Split text into lines that fit within max_width
            lines = self._wrap_text(text, font, max_width, draw)
            
            if not lines:
                current_size -= 1
                continue
            
            try:
                # Calculate total height needed
                line_height = self._get_line_height(font, draw)
                total_height = len(lines) * line_height * (1 + self.config.line_spacing_percent / 100)
                
                if total_height <= max_height:
                    return font, lines
                    
            except Exception as e:
                logger.warning(f"Font loading failed for size {current_size}: {e}")
            
            current_size -= 1
        
        # Fallback to minimum size
        try:
            font = get_system_font_for_script(script, max(min_size, 8), str(font_path))
            lines = self._wrap_text(text, font, max_width, draw)
            return font, lines
        except Exception as e:
            logger.error(f"Failed to load font at minimum size: {e}")
            raise ImageProcessingError(f"Font loading failed: {e}")
    
    def _wrap_text(self, text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.Draw) -> List[str]:
        """Wrap text to fit within specified width."""
        if not text.strip():
            return [""]
        
        lines = []
        paragraphs = text.split('\\n')
        
        for paragraph in paragraphs:
            if not paragraph.strip():
                lines.append("")
                continue
            
            words = paragraph.split()
            current_line = ""
            
            for word in words:
                test_line = current_line + (" " if current_line else "") + word
                bbox = draw.textbbox((0, 0), test_line, font=font)
                line_width = bbox[2] - bbox[0]
                
                if line_width <= max_width:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line)
                        current_line = word
                    else:
                        # Word is too long, try to break it
                        current_line = self._break_long_word(word, font, max_width, draw)
                        if isinstance(current_line, list):
                            lines.extend(current_line[:-1])
                            current_line = current_line[-1]
            
            if current_line:
                lines.append(current_line)
        
        return lines
    
    def _break_long_word(self, word: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.Draw) -> Union[str, List[str]]:
        """Break a word that's too long to fit on one line."""
        if len(word) <= 1:
            return word
        
        lines = []
        current_part = ""
        
        for char in word:
            test_part = current_part + char
            bbox = draw.textbbox((0, 0), test_part, font=font)
            width = bbox[2] - bbox[0]
            
            if width <= max_width:
                current_part = test_part
            else:
                if current_part:
                    lines.append(current_part)
                    current_part = char
                else:
                    # Even single character is too wide
                    return char
        
        if current_part:
            lines.append(current_part)
        
        return lines if len(lines) > 1 else lines[0] if lines else word
    
    def _get_line_height(self, font: ImageFont.FreeTypeFont, draw: ImageDraw.Draw) -> int:
        """Get the height of a line for the given font."""
        try:
            ascent, descent = font.getmetrics()
            return ascent + descent
        except AttributeError:
            # Fallback method
            bbox = draw.textbbox((0, 0), "Ay", font=font)
            return bbox[3] - bbox[1]
    
    def draw_text_on_image(self, image_path: Union[str, Path], text: str, font_path: Union[str, Path],
                          output_path: Union[str, Path], font_size: int = 1000, margin: int = 2,
                          text_color: Union[Tuple[int, int, int], str] = (0, 0, 0)) -> Path:
        """
        Draw centered text on an image with automatic font size adjustment.
        
        Args:
            image_path: Path to the source image
            text: Text to draw
            font_path: Path to the font file
            output_path: Path to save the result
            font_size: Initial font size
            margin: Margin around text area
            text_color: Text color as RGB tuple or color name
            
        Returns:
            Path to the output image
        """
        image_path = self._validate_image_path(image_path)
        font_path = Path(font_path)
        output_path = self._validate_output_path(output_path)
        
        if not font_path.exists():
            raise FileSystemError(f"Font file does not exist: {font_path}")
        
        try:
            with Image.open(image_path) as img:
                img = img.convert('RGB')
                draw = ImageDraw.Draw(img)
                
                # Calculate available text area
                max_width = max(1, img.width - 2 * margin)
                max_height = max(1, img.height - 2 * margin)
                
                # Find optimal font and text layout
                font, lines = self._find_optimal_font_size(text, max_width, max_height, font_path, font_size)
                
                if not lines:
                    logger.warning("No text to draw")
                    img.save(output_path)
                    return output_path
                
                # Calculate positioning
                line_height = self._get_line_height(font, draw)
                total_text_height = len(lines) * line_height * (1 + self.config.line_spacing_percent / 100)
                
                y_start = margin + (max_height - total_text_height) // 2
                
                # Draw each line
                current_y = int(y_start)
                for line in lines:
                    if not line:
                        current_y += line_height
                        continue
                    
                    # Center horizontally
                    bbox = draw.textbbox((0, 0), line, font=font)
                    line_width = bbox[2] - bbox[0]
                    x = margin + (max_width - line_width) // 2
                    
                    # Draw the text
                    draw.text((int(x), current_y), line, font=font, fill=text_color)
                    
                    # Move to next line
                    current_y += int(line_height * (1 + self.config.line_spacing_percent / 100))
                
                img.save(output_path)
                logger.debug(f"Drew text on image: {output_path}")
                
                return output_path
        
        except Exception as e:
            logger.error(f"Failed to draw text on image: {e}")
            raise ImageProcessingError(f"Text drawing failed: {e}")
    
    def paste_image_on_image(self, base_image_path: Union[str, Path], overlay_image_path: Union[str, Path],
                           x: int, y: int, output_path: Union[str, Path]) -> Path:
        """
        Paste an overlay image onto a base image at specified coordinates.
        
        Args:
            base_image_path: Path to the base image
            overlay_image_path: Path to the overlay image
            x: X coordinate for pasting
            y: Y coordinate for pasting
            output_path: Path to save the result
            
        Returns:
            Path to the output image
        """
        base_image_path = self._validate_image_path(base_image_path)
        overlay_image_path = self._validate_image_path(overlay_image_path)
        output_path = self._validate_output_path(output_path)
        
        try:
            with Image.open(base_image_path) as base_img:
                base_img = base_img.convert('RGBA')
                
                with Image.open(overlay_image_path) as overlay_img:
                    overlay_img = overlay_img.convert('RGBA')
                    
                    # Paste with alpha transparency support
                    base_img.paste(overlay_img, (int(x), int(y)), overlay_img)
                    
                    # Convert back to RGB if needed
                    if base_img.mode == 'RGBA':
                        rgb_img = Image.new('RGB', base_img.size, (255, 255, 255))
                        rgb_img.paste(base_img, mask=base_img.split()[-1])
                        base_img = rgb_img
                    
                    base_img.save(output_path)
                    logger.debug(f"Pasted overlay onto base image: {output_path}")
                    
                    return output_path
        
        except Exception as e:
            logger.error(f"Failed to paste images: {e}")
            raise ImageProcessingError(f"Image pasting failed: {e}")