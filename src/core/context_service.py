"""
Service de gestion du contexte des mangas pour améliorer la traduction.
"""

import logging
from typing import Optional, Dict, Any
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class MangaContextService:
    """
    Service pour gérer le contexte des mangas et enrichir la traduction.
    
    Recherche et charge automatiquement les fichiers CONTEXT.txt dans les dossiers
    de manga pour fournir du contexte aux traductions.
    """
    
    def __init__(self):
        self._context_cache: Dict[str, str] = {}
        logger.info("MangaContextService initialized")
    
    def find_context_file(self, manga_dir: Path) -> Optional[Path]:
        """
        Recherche un fichier CONTEXT.txt dans le dossier manga.
        
        Args:
            manga_dir: Chemin vers le dossier du manga
            
        Returns:
            Path vers le fichier CONTEXT.txt s'il existe, sinon None
        """
        if not manga_dir.exists() or not manga_dir.is_dir():
            return None
        
        # Chercher CONTEXT.txt dans le dossier manga
        context_file = manga_dir / "CONTEXT.txt"
        if context_file.exists() and context_file.is_file():
            logger.debug(f"Context file found: {context_file}")
            return context_file
        
        # Chercher d'autres variantes possibles
        for variant in ["context.txt", "Context.txt", "CONTEXTE.txt", "contexte.txt", "README.txt"]:
            variant_file = manga_dir / variant
            if variant_file.exists() and variant_file.is_file():
                logger.debug(f"Context file variant found: {variant_file}")
                return variant_file
        
        logger.debug(f"No context file found in {manga_dir}")
        return None
    
    def load_context(self, context_file: Path) -> Optional[str]:
        """
        Charge le contenu d'un fichier de contexte.
        
        Args:
            context_file: Chemin vers le fichier de contexte
            
        Returns:
            Contenu du fichier ou None si erreur
        """
        try:
            with open(context_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            if content:
                logger.info(f"Context loaded from {context_file.name}: {len(content)} characters")
                return content
            else:
                logger.warning(f"Context file is empty: {context_file}")
                return None
                
        except UnicodeDecodeError:
            # Essayer d'autres encodages
            try:
                with open(context_file, 'r', encoding='latin-1') as f:
                    content = f.read().strip()
                logger.info(f"Context loaded with latin-1 encoding: {len(content)} characters")
                return content
            except Exception as e:
                logger.error(f"Failed to read context file with latin-1: {e}")
        
        except Exception as e:
            logger.error(f"Failed to load context from {context_file}: {e}")
        
        return None
    
    def get_manga_context(self, manga_dir: Path) -> Optional[str]:
        """
        Récupère le contexte d'un manga (avec cache).
        
        Args:
            manga_dir: Chemin vers le dossier du manga
            
        Returns:
            Contexte du manga ou None si non trouvé
        """
        manga_name = manga_dir.name
        
        # Vérifier le cache
        if manga_name in self._context_cache:
            logger.debug(f"Using cached context for {manga_name}")
            return self._context_cache[manga_name]
        
        # Chercher le fichier de contexte
        context_file = self.find_context_file(manga_dir)
        if not context_file:
            self._context_cache[manga_name] = None
            return None
        
        # Charger le contexte
        context = self.load_context(context_file)
        self._context_cache[manga_name] = context
        
        return context
    
    def format_context_for_translation(self, context: str) -> str:
        """
        Formate le contexte pour l'inclure dans le prompt de traduction.
        
        Args:
            context: Contexte brut du manga
            
        Returns:
            Contexte formaté pour le prompt
        """
        if not context:
            return ""
        
        # Limiter la longueur du contexte pour éviter des prompts trop longs
        max_context_length = 500
        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."
            logger.debug(f"Context truncated to {max_context_length} characters")
        
        # Formater le contexte
        formatted_context = f"""
STORY CONTEXT:
{context.strip()}

Use this context to provide more accurate and contextually appropriate translations for the manga dialogue and text.
"""
        
        return formatted_context.strip()
    
    def get_context_for_chapter(self, chapter_path: Path) -> Optional[str]:
        """
        Récupère le contexte pour un chapitre spécifique.
        
        Args:
            chapter_path: Chemin vers le dossier du chapitre
            
        Returns:
            Contexte formaté pour la traduction ou None
        """
        # Le dossier manga est le parent du dossier chapitre
        manga_dir = chapter_path.parent
        
        context = self.get_manga_context(manga_dir)
        if not context:
            return None
        
        return self.format_context_for_translation(context)
    
    def clear_cache(self):
        """Vide le cache des contextes."""
        self._context_cache.clear()
        logger.info("Context cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Obtient des informations sur le cache des contextes.
        
        Returns:
            Dict avec les stats du cache
        """
        cached_mangas = [name for name, context in self._context_cache.items() if context is not None]
        
        return {
            "total_entries": len(self._context_cache),
            "cached_contexts": len(cached_mangas),
            "cached_mangas": cached_mangas
        }