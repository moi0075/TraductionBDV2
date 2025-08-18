"""
Service de filtrage des artefacts OCR avec LLM.
"""

import logging
import json
import time
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

import ollama

from ..config import TranslationConfig
from ..exceptions import TranslationError

logger = logging.getLogger(__name__)


class OCRFilterServiceInterface(ABC):
    """Interface pour les services de filtrage OCR."""
    
    @abstractmethod
    def filter_ocr_artifacts(self, clusters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filtre les artefacts OCR d'une liste de clusters."""
        pass


class OllamaOCRFilterService(OCRFilterServiceInterface):
    """
    Service de filtrage des artefacts OCR utilisant Ollama.
    
    Utilise un LLM pour identifier et filtrer les artefacts OCR
    en gardant seulement le vrai texte des mangas.
    """
    
    def __init__(self, config: TranslationConfig):
        self.config = config
        self._last_request_time = 0.0
        self._min_request_interval = 1.0  # Minimum entre requêtes
        
        logger.info(f"OCRFilterService initialized with model: {config.model}")
    
    def _rate_limit(self) -> None:
        """Apply rate limiting entre requêtes."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self._min_request_interval:
            sleep_time = self._min_request_interval - time_since_last
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
            time.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def _build_filter_prompt(self, clusters: List[Dict[str, Any]]) -> tuple[str, str]:
        """Build the filtering prompt in English for better LLM performance."""
        # Prepare clusters as JSON for the LLM
        clusters_json = json.dumps(clusters, ensure_ascii=False, indent=2)
        
        # Main prompt in English
        prompt = f"""You are an assistant specialized in filtering real text from OCR artifacts in manga images.

Here is a list of clusters in JSON format:
{clusters_json}

For each cluster, add a new field "is_real_text":
- TRUE if it's real text (dialogue, thoughts, onomatopoeia, narration, etc.)
- FALSE if it's an artifact (e.g., "00", "##", "G", "3", isolated symbols, noise, etc.)

Return only the complete JSON with the new field added, no other explanation."""
        
        # System prompt in English
        system_prompt = """You are an expert in filtering OCR artifacts for manga. 
You precisely identify real text (dialogue, narration, onomatopoeia) and remove artifacts.
Respond ONLY with valid JSON, no other text."""
        
        return prompt, system_prompt
    
    def _parse_filter_response(self, response: str, original_count: int) -> List[Dict[str, Any]]:
        """Parse la réponse du LLM pour extraire les clusters filtrés."""
        response = response.strip()
        
        # Nettoyer la réponse
        response = response.replace('```json', '').replace('```', '').strip()
        
        try:
            # Parser le JSON
            filtered_clusters = json.loads(response)
            
            if not isinstance(filtered_clusters, list):
                raise TranslationError("La réponse n'est pas une liste JSON")
            
            if len(filtered_clusters) != original_count:
                logger.warning(f"Nombre de clusters différent: {len(filtered_clusters)} vs {original_count}")
            
            # Vérifier que chaque cluster a le champ is_real_text
            for i, cluster in enumerate(filtered_clusters):
                if 'is_real_text' not in cluster:
                    logger.warning(f"Cluster {i} manque le champ 'is_real_text', défini à False")
                    cluster['is_real_text'] = False
            
            return filtered_clusters
            
        except json.JSONDecodeError as e:
            logger.error(f"Erreur parsing JSON: {e}")
            logger.error(f"Réponse: {response[:200]}...")
            raise TranslationError(f"Réponse JSON invalide: {e}")
    
    def _perform_filter_request(self, prompt: str, system_prompt: str) -> str:
        """Effectue une requête de filtrage vers Ollama."""
        self._rate_limit()
        
        try:
            response = ollama.chat(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                options={
                    "temperature": 0.1,  # Très basse température pour consistance
                    "top_p": 0.9,
                    "top_k": 40
                }
            )
            
            if not response or 'message' not in response:
                raise TranslationError("Réponse invalide d'Ollama")
            
            content = response['message']['content']
            if not content:
                raise TranslationError("Réponse vide d'Ollama")
            
            return content.strip()
            
        except Exception as e:
            logger.error(f"Requête de filtrage échouée: {e}")
            raise TranslationError(f"Erreur Ollama: {e}")
    
    def filter_ocr_artifacts(self, clusters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filtre les artefacts OCR d'une liste de clusters.
        
        Args:
            clusters: Liste des clusters OCR à filtrer
            
        Returns:
            Liste des clusters avec le champ is_real_text ajouté
            
        Raises:
            TranslationError: Si le filtrage échoue
        """
        if not clusters:
            logger.info("Aucun cluster à filtrer")
            return []
        
        start_time = time.time()
        logger.info(f"Filtrage de {len(clusters)} clusters OCR...")
        
        # Construire le prompt
        prompt, system_prompt = self._build_filter_prompt(clusters)
        
        # Retry logic
        max_retries = self.config.max_retries
        last_exception = None
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.debug(f"Tentative de filtrage {attempt}/{max_retries}")
                
                # Effectuer la requête
                response = self._perform_filter_request(prompt, system_prompt)
                logger.debug(f"Réponse filtrage: {response[:200]}...")
                
                # Parser la réponse
                filtered_clusters = self._parse_filter_response(response, len(clusters))
                
                # Compter les vrais textes
                real_text_count = sum(1 for cluster in filtered_clusters if cluster.get('is_real_text', False))
                processing_time = time.time() - start_time
                
                logger.info(f"Filtrage réussi en {processing_time:.2f}s: {real_text_count}/{len(clusters)} clusters gardés")
                
                return filtered_clusters
                
            except Exception as e:
                last_exception = e
                logger.error(f"Tentative {attempt} échouée: {e}")
                
                if attempt < max_retries:
                    wait_time = min(2 ** (attempt - 1), 30)
                    logger.info(f"Attente {wait_time}s avant retry...")
                    time.sleep(wait_time)
        
        # Toutes les tentatives ont échoué
        error_msg = f"Filtrage échoué après {max_retries} tentatives"
        if last_exception:
            error_msg += f". Dernière erreur: {last_exception}"
        
        logger.error(error_msg)
        raise TranslationError(error_msg)
    
    def get_real_text_clusters(self, clusters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Récupère seulement les clusters identifiés comme du vrai texte.
        
        Args:
            clusters: Liste des clusters avec le champ is_real_text
            
        Returns:
            Liste des clusters filtrés (seulement le vrai texte)
        """
        if not clusters:
            return []
        
        real_clusters = [cluster for cluster in clusters if cluster.get('is_real_text', False)]
        
        logger.info(f"Clusters réels: {len(real_clusters)}/{len(clusters)}")
        
        return real_clusters
    
    def is_service_available(self) -> bool:
        """Vérifie si le service de filtrage est disponible."""
        try:
            # Test simple avec un cluster de test
            test_clusters = [{
                "text": "Hello",
                "bbox": [0, 0, 100, 100],
                "confidence": 0.9
            }]
            
            result = self.filter_ocr_artifacts(test_clusters)
            return len(result) > 0 and 'is_real_text' in result[0]
            
        except Exception as e:
            logger.error(f"Service de filtrage indisponible: {e}")
            return False