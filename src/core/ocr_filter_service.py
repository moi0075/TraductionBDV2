"""
Service de filtrage des artefacts OCR avec LLM.
"""

import logging
import json
import time
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

import ollama

from ..config import OCRFilterConfig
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
    
    def __init__(self, config: OCRFilterConfig):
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
        # Log du texte envoyé au filtrage
        print(f"\n🔍 === FILTRAGE OCR - TEXTES ENVOYÉS AU LLM ===")
        texts_to_analyze = []
        for i, cluster in enumerate(clusters):
            text = cluster.get('text', '')
            confidence = cluster.get('confidence', 0)
            print(f"   📝 Cluster {i}: '{text}' (confiance: {confidence:.2f})")
            texts_to_analyze.append(text)
        print(f"🔍 === FIN TEXTES ENVOYÉS AU LLM FILTRAGE ===\n")
        
        # Prepare simple text list for the LLM
        texts_json = json.dumps(texts_to_analyze, ensure_ascii=False, indent=2)
        cluster_count = len(clusters)
        
        # Main prompt in English - Format JSON structuré simplifié
        prompt = f"""You are an assistant specialized in filtering real text from OCR artifacts in manga images.

Here is a list of {cluster_count} texts extracted from manga:
{texts_json}

For each text, determine if it's real text or an OCR artifact:

✅ KEEP AS "true" - REAL TEXT (even if messy):
- Any dialogue, even with weird capitalization: "I'm nOT SuRE", "NEVERTHELESS"  
- Incomplete sentences (normal in manga): "EMPLOYEES CAPABLE OF PROTECTING YOU"
- Conversational text with punctuation: "WE DON'T HAVE ANY"
- Names, places, emotions: "NAMGOONG FAMILY", "ARGH!", "Hmm..."
- Any coherent words or phrases, even if cut off or strangely formatted

❌ REJECT AS "false" - ONLY TRUE ARTIFACTS:
- Single meaningless characters: "G", "3", "#", "@" 
- Pure numbers without context: "00", "123", "01"
- Repetitive symbols: "##", "***", "---"
- OCR noise: random character combinations like "xQp", "kj3"
- Page numbers alone: "1", "27" (unless part of dialogue)

CRITICAL: Manga dialogue is often informal, cut off, or weirdly formatted - this is NORMAL and should be KEPT!
Only reject obvious OCR errors and meaningless symbols.

IMPORTANT: Return your response in this EXACT JSON format:
{{"filtered_clusters": [list of exactly {cluster_count} boolean strings: "true" or "false"]}}

The list must have exactly {cluster_count} elements in the same order as the input texts."""
        
        # System prompt in English - Format JSON structuré
        system_prompt = f"""You are an expert in filtering OCR artifacts for manga dialogue and text.

KEY PRINCIPLE: KEEP ALL REAL DIALOGUE, even if messy or incomplete - manga text is naturally informal!

ONLY reject true OCR artifacts:
- Isolated symbols/characters with no meaning
- Random number sequences  
- Repetitive symbol patterns
- Garbled character combinations

DO NOT reject:
- Dialogue with mixed capitalization (very common in manga)
- Incomplete sentences or phrases (normal in speech bubbles)
- Emotional expressions, names, or conversational text
- Any text that could reasonably be dialogue or narration

Be LIBERAL with keeping text - when in doubt, KEEP IT.

Respond ONLY with valid JSON in this format: {{"filtered_clusters": [array of exactly {cluster_count} "true"/"false" strings]}}, no other text."""
        
        return prompt, system_prompt
    
    def _parse_filter_response(self, response: str, original_clusters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Parse la réponse du LLM pour extraire les décisions de filtrage et reconstruire les clusters."""
        response = response.strip()
        
        # Debug: Afficher la réponse brute
        print(f"\n🔍 DEBUG FILTRAGE - Réponse brute du LLM:")
        print(f"'{response}'")
        print(f"🔍 DEBUG FILTRAGE - Longueur: {len(response)} caractères\n")
        
        # Nettoyer la réponse
        response = response.replace('```json', '').replace('```', '').strip()
        
        try:
            # Parser le JSON
            parsed_json = json.loads(response)
            
            print(f"🔍 DEBUG FILTRAGE - Type JSON parsé: {type(parsed_json)}")
            if isinstance(parsed_json, dict):
                print(f"🔍 DEBUG FILTRAGE - Clés dict: {list(parsed_json.keys())}")
            
            # Si c'est un dictionnaire, chercher la clé attendue
            if isinstance(parsed_json, dict):
                # Chercher la clé spécifique "filtered_clusters"
                if 'filtered_clusters' in parsed_json:
                    filter_decisions = parsed_json['filtered_clusters']
                    print(f"✅ Format structuré détecté: {{\"filtered_clusters\": [...]}}")
                else:
                    print(f"❌ Clé 'filtered_clusters' manquante dans: {list(parsed_json.keys())}")
                    raise TranslationError(f"Format JSON incorrect - clé 'filtered_clusters' manquante: {list(parsed_json.keys())}")
            else:
                raise TranslationError(f"Format JSON incorrect - dictionnaire attendu, reçu: {type(parsed_json)}")
            
            if len(filter_decisions) != len(original_clusters):
                logger.warning(f"Nombre de décisions différent: {len(filter_decisions)} vs {len(original_clusters)}")
            
            # Reconstruire les clusters avec le champ is_real_text
            filtered_clusters = []
            for i, (cluster, decision) in enumerate(zip(original_clusters, filter_decisions)):
                # Copier le cluster original
                new_cluster = cluster.copy()
                
                # Convertir la décision en boolean
                if isinstance(decision, str):
                    is_real = decision.lower() == "true"
                elif isinstance(decision, bool):
                    is_real = decision
                else:
                    logger.warning(f"Décision invalide pour cluster {i}: {decision}, définie à False")
                    is_real = False
                
                new_cluster['is_real_text'] = is_real
                filtered_clusters.append(new_cluster)
                
                print(f"🔍 Cluster {i}: '{cluster.get('text', '')}' → {'GARDÉ' if is_real else 'REJETÉ'}")
            
            return filtered_clusters
            
        except json.JSONDecodeError as e:
            logger.error(f"Erreur parsing JSON: {e}")
            logger.error(f"Réponse complète: {response}")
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
                format='json'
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
        
        # Filtre par longueur de cluster (≤3 caractères rejetés)
        print(f"\n📏 === FILTRAGE PAR LONGUEUR (≤3 caractères) ===")
        length_filtered_clusters = []
        rejected_by_length = 0
        
        for i, cluster in enumerate(clusters):
            text = cluster.get('text', '').strip()
            text_length = len(text)
            
            if text_length <= 3:
                print(f"   ❌ REJETÉ (longueur {text_length}): '{text}'")
                rejected_by_length += 1
                # Marquer comme non-réel mais garder dans la liste
                new_cluster = cluster.copy()
                new_cluster['is_real_text'] = False
                length_filtered_clusters.append(new_cluster)
            else:
                print(f"   ✅ GARDÉ (longueur {text_length}): '{text}'")
                length_filtered_clusters.append(cluster)
        
        print(f"📏 === FIN FILTRAGE LONGUEUR: {rejected_by_length}/{len(clusters)} rejetés ===\n")
        
        start_time = time.time()
        logger.info(f"Filtrage de {len(length_filtered_clusters)} clusters OCR (après filtre longueur)...")
        
        # Construire le prompt seulement pour les clusters non-rejetés par longueur
        clusters_for_llm = [c for c in length_filtered_clusters if not c.get('is_real_text') == False]
        
        # Si tous les clusters ont été rejetés par longueur, retourner directement
        if not clusters_for_llm:
            logger.info("Tous les clusters ont été rejetés par le filtre de longueur")
            return length_filtered_clusters
        
        # Construire le prompt pour les clusters restants
        prompt, system_prompt = self._build_filter_prompt(clusters_for_llm)
        
        # Retry logic
        max_retries = self.config.max_retries
        last_exception = None
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.debug(f"Tentative de filtrage {attempt}/{max_retries}")
                
                # Effectuer la requête
                response = self._perform_filter_request(prompt, system_prompt)
                logger.debug(f"Réponse filtrage: {response[:200]}...")
                
                # Parser la réponse seulement pour les clusters envoyés au LLM
                llm_filtered_clusters = self._parse_filter_response(response, clusters_for_llm)
                
                # Fusionner avec les clusters rejetés par longueur
                filtered_clusters = []
                llm_index = 0
                
                for cluster in length_filtered_clusters:
                    if cluster.get('is_real_text') == False:
                        # Cluster déjà rejeté par longueur
                        filtered_clusters.append(cluster)
                    else:
                        # Cluster traité par le LLM
                        filtered_clusters.append(llm_filtered_clusters[llm_index])
                        llm_index += 1
                
                # Log des résultats du filtrage
                print(f"\n🧹 === RÉSULTATS DU FILTRAGE OCR ===")
                real_text_count = 0
                for cluster in filtered_clusters:
                    is_real = cluster.get('is_real_text', False)
                    text = cluster.get('text', '')
                    if is_real:
                        print(f"   ✅ GARDÉ: '{text}'")
                        real_text_count += 1
                    else:
                        print(f"   ❌ REJETÉ: '{text}' (artefact)")
                print(f"🧹 === FIN RÉSULTATS FILTRAGE: {real_text_count}/{len(clusters)} gardés ===\n")
                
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