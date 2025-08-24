"""
Translation service with robust error handling and rate limiting.
"""

import logging
import time
import json
import re
import subprocess
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
from pathlib import Path

import ollama

from ..config import TranslationConfig
from ..models import TranslationResult
from ..exceptions import TranslationError, ValidationError


logger = logging.getLogger(__name__)


class TranslationServiceInterface(ABC):
    """Interface for translation services."""
    
    @abstractmethod
    def translate_batch(self, texts: List[str], source_lang: str = "auto", target_lang: str = "fr") -> List[TranslationResult]:
        """Translate a batch of texts."""
        pass
    
    @abstractmethod
    def translate_single(self, text: str, source_lang: str = "auto", target_lang: str = "fr") -> TranslationResult:
        """Translate a single text."""
        pass


class OllamaTranslationService(TranslationServiceInterface):
    """
    Professional translation service using Ollama with error handling and caching.
    
    Features:
    - Intelligent retry logic with exponential backoff
    - Result caching for performance
    - Rate limiting to prevent API abuse
    - Robust response parsing with multiple fallback strategies
    - Comprehensive logging and monitoring
    """
    
    def __init__(self, config: TranslationConfig):
        self.config = config
        self._last_request_time = 0.0
        self._min_request_interval = 1.0  # Minimum seconds between requests
        
        logger.info(f"TranslationService initialized with model: {config.model}")
    
    def _rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self._min_request_interval:
            sleep_time = self._min_request_interval - time_since_last
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
            time.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def _validate_texts(self, texts: List[str]) -> None:
        """Validate input texts."""
        if not isinstance(texts, list):
            raise ValidationError("Texts must be a list")
        
        if not texts:
            raise ValidationError("Texts list cannot be empty")
        
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValidationError(f"Text at index {i} must be a string")
        
        # Check for excessively long texts that might cause issues
        max_length = 1000  # Reasonable limit for manga text
        for i, text in enumerate(texts):
            if len(text) > max_length:
                logger.warning(f"Text at index {i} is very long ({len(text)} chars): {text[:50]}...")
    
    def _get_language_full_name(self, language_code: str) -> str:
        """Convert language code to full language name for better LLM understanding."""
        language_mapping = {
            "auto": "automatically detected language",
            "fr": "French",
            "en": "English", 
            "es": "Spanish",
            "de": "German",
            "it": "Italian",
            "pt": "Portuguese",
            "ru": "Russian",
            "ja": "Japanese",
            "ko": "Korean",
            "zh": "Chinese",
            "ar": "Arabic",
            "hi": "Hindi",
            "th": "Thai",
            "vi": "Vietnamese"
        }
        return language_mapping.get(language_code.lower(), language_code)
    
    def _build_translation_prompt(self, texts: List[str], source_lang: str, target_lang: str, context: Optional[str] = None) -> tuple[str, str]:
        """Build the translation prompt and system prompt with optional context."""
        # Convert language codes to full names for better LLM understanding
        source_lang_full = self._get_language_full_name(source_lang)
        target_lang_full = self._get_language_full_name(target_lang)
        
        # Clean texts and remove OCR artifacts
        cleaned_texts = []
        for text in texts:
            # Remove common OCR artifacts
            cleaned = re.sub(r'[/#*@$%&]', '', text.strip())
            cleaned = re.sub(r'\\s+', ' ', cleaned)
            if cleaned:
                cleaned_texts.append(cleaned)
        
        # Build the main prompt with optional context
        context_part = ""
        if context:
            context_part = f"\n{context}\n\n"
        
        # prompt = (
        #     f"You translate text from {source_lang_full} to {target_lang_full} in a natural and fluent style for webtoon/manga dialogue."
        #     f"{context_part}"
        #     "Instructions: Translate each text naturally and fluently."
        #     "If you cannot translate a text, leave it as-is. "
        #     f"Texts to translate: {json.dumps(cleaned_texts, ensure_ascii=False)}\n\n"
        #     "IMPORTANT: Return your response in this EXACT JSON format:\n"
        #     + f'{{"translations": [array of {len(cleaned_texts)} translated strings]}}\n'
        #     "Do not return just the array - wrap it in an object with the 'translations' key."
        # )
        prompt = (
        f"You are a professional translator specializing in webtoon and manga dialogue. "
        f"Your task is to translate text from {source_lang_full} to {target_lang_full} "
        "in a natural, fluent, and engaging way that feels authentic to native speakers. "
        "Do not translate word-for-word. Instead, prioritize readability, tone, and natural dialogue flow. "
        "You may rephrase, adapt, or slightly rewrite expressions so the result sounds like real speech in the target language. "
        "If needed, you can invent small connectors or slight adjustments to make the text feel smooth and coherent, "
        "but do not add entirely new meaning that changes the story. "
        f"{context_part}"
        "Instructions: "
        "- Translate each text naturally and fluently. "
        "- Maintain the original intention, tone, and character personality. "
        "- Make sure each part is understandable, well-articulated, and flows as if it were originally written in the target language. "
        "- If a text cannot be translated (e.g. name, onomatopoeia), leave it as-is. "
        f"Texts to translate: {json.dumps(cleaned_texts, ensure_ascii=False)}\n\n"
        "IMPORTANT: Return your response in this EXACT JSON format:\n"
        + f'{{"translations": [array of {len(cleaned_texts)} translated strings]}}\n'
        "Do not return just the array - wrap it in an object with the 'translations' key."
    )

        
        # Build the system prompt with context awareness
        context_awareness = ""
        if context:
            context_awareness = " Use the provided story context to ensure translations are contextually appropriate."
        
        system_prompt = (
            f"You are a professional translator specializing in manga/webtoon dialogue from {source_lang_full} to {target_lang_full}. "
            'ONLY output valid JSON in this format: ' + f'{{"translations": [array of exactly {len(cleaned_texts)} translated strings]}}. '
            f"Use natural, conversational language appropriate for comic dialogue.{context_awareness}"
        )
        
        return prompt, system_prompt
    
    def _parse_translation_response(self, response: str, expected_count: int) -> List[str]:
        """
        Parse translation response with multiple fallback strategies.
        
        Args:
            response: Raw response from the translation service
            expected_count: Expected number of translations
            
        Returns:
            List of translated texts
            
        Raises:
            TranslationError: If parsing fails
        """
        # Remove common wrapper text and clean the response
        response = response.strip()
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        
        # Remove markdown JSON blocks
        response = re.sub(r'```json\s*', '', response)
        response = re.sub(r'```\s*$', '', response)
        response = response.strip()
        
        # Parse JSON avec format structuré obligatoire
        try:
            parsed_json = json.loads(response)
            
            # Vérifier que c'est un dictionnaire avec la clé "translations"
            if isinstance(parsed_json, dict) and 'translations' in parsed_json:
                translations = parsed_json['translations']
                if isinstance(translations, list) and len(translations) == expected_count:
                    print(f"✅ Format structuré détecté: {{\"translations\": [...]}}")
                    return [str(t) for t in translations]
                else:
                    raise TranslationError(f"La clé 'translations' doit contenir une liste de {expected_count} éléments, reçu: {len(translations) if isinstance(translations, list) else type(translations)}")
            else:
                raise TranslationError(f"Format JSON incorrect - clé 'translations' manquante dans: {list(parsed_json.keys()) if isinstance(parsed_json, dict) else type(parsed_json)}")
                
        except json.JSONDecodeError as e:
            raise TranslationError(f"Réponse JSON invalide: {e}")
    
    def _perform_translation_request(self, prompt: str, system_prompt: str) -> str:
        """Perform a single translation request."""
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
                raise TranslationError("Invalid response format from Ollama")
            
            content = response['message']['content']
            if not content:
                raise TranslationError("Empty response from Ollama")
            
            return content.strip()
        
        except Exception as e:
            logger.error(f"Translation request failed: {e}")
            raise TranslationError(f"Ollama request failed: {e}")
    
    def translate_batch(self, texts: List[str], source_lang: str = "auto", target_lang: str = "fr", context: Optional[str] = None) -> List[TranslationResult]:
        """
        Translate a batch of texts with retry logic and caching.
        
        Args:
            texts: List of texts to translate
            source_lang: Source language (auto-detect if 'auto')
            target_lang: Target language
            context: Optional story context to improve translation quality
            
        Returns:
            List of translation results
            
        Raises:
            TranslationError: If translation fails after all retries
            ValidationError: If input is invalid
        """
        start_time = time.time()
        
        # DEBUG: Log des paramètres de traduction reçus
        logger.info(f"🌍 TRANSLATION_SERVICE: Traduction {source_lang} → {target_lang} pour {len(texts)} textes")
        
        self._validate_texts(texts)
        
        context_info = f" (with context: {len(context)} chars)" if context else ""
        logger.info(f"Translating {len(texts)} texts from {source_lang} to {target_lang}{context_info}")
        
        # Log des textes à traduire (pas de filtrage par longueur ici, fait dans le pipeline)
        print(f"\n🌍 === TEXTES À TRADUIRE (déjà filtrés par le pipeline) ===")
        for i, text in enumerate(texts):
            print(f"   📝 Texte {i}: '{text}'")
        print(f"🌍 === FIN TEXTES À TRADUIRE ===\n")
        
        prompt, system_prompt = self._build_translation_prompt(texts, source_lang, target_lang, context)
        
        # DEBUG: Affichage des prompts pour debug
        print(f"\n🤖 === PROMPTS ENVOYÉS AU LLM DE TRADUCTION ===")
        print(f"📋 SYSTEM PROMPT:")
        print(f"   {system_prompt}")
        print(f"💬 USER PROMPT:")
        print(f"   {prompt}")
        print(f"🤖 === FIN PROMPTS TRADUCTION ===\n")
        
        last_exception = None
        
        # Retry logic with exponential backoff
        for attempt in range(1, self.config.max_retries + 1):
            try:
                logger.debug(f"Translation attempt {attempt}/{self.config.max_retries}")
                
                response = self._perform_translation_request(prompt, system_prompt)
                logger.debug(f"Raw translation response: {response[:200]}...")
                
                translations = self._parse_translation_response(response, len(texts))
                
                # Log des traductions reçues
                print(f"\n✅ === TRADUCTIONS REÇUES DU LLM ===")
                for i, translation in enumerate(translations):
                    print(f"   📝 Traduction {i}: '{translation}'")
                print(f"✅ === FIN TRADUCTIONS REÇUES ===\n")
                
                # Create TranslationResult objects
                processing_time = time.time() - start_time
                results = []
                
                print(f"\n📝 === TRADUCTIONS FINALES ===")
                for i, (original, translated) in enumerate(zip(texts, translations)):
                    # Convert to uppercase for manga style
                    final_translation = translated.upper()
                    print(f"   🔄 '{original}' → '{final_translation}'")
                    
                    results.append(TranslationResult(
                        original_text=original,
                        translated_text=final_translation,
                        confidence=0.9,  # High confidence for successful parsing
                        processing_time=processing_time / len(texts),
                        model_used=self.config.model
                    ))
                print(f"📝 === FIN TRADUCTIONS FINALES ===\n")
                
                logger.info(f"Translation successful in {processing_time:.2f}s")
                return results
            
            except Exception as e:
                last_exception = e
                logger.error(f"Translation attempt {attempt} failed: {e}")
                
                if attempt < self.config.max_retries:
                    wait_time = min(2 ** (attempt - 1), 30)  # Cap at 30 seconds
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
        
        # All attempts failed
        error_msg = f"Translation failed after {self.config.max_retries} attempts"
        if last_exception:
            error_msg += f". Last error: {last_exception}"
        
        logger.error(error_msg)
        raise TranslationError(error_msg)
    
    def translate_single(self, text: str, source_lang: str = "auto", target_lang: str = "fr", context: Optional[str] = None) -> TranslationResult:
        """
        Translate a single text.
        
        Args:
            text: Text to translate
            source_lang: Source language
            target_lang: Target language
            context: Optional story context
            
        Returns:
            Translation result
        """
        results = self.translate_batch([text], source_lang, target_lang, context)
        return results[0]
    
    def is_service_available(self) -> bool:
        """Check if the translation service is available."""
        try:
            # Try a simple test translation
            test_result = self.translate_single("test", "en", "fr")
            return test_result.translated_text is not None
        except Exception as e:
            logger.error(f"Translation service unavailable: {e}")
            return False
    
    def is_ollama_running(self) -> bool:
        """Vérifie si Ollama est disponible."""
        try:
            # Test simple avec la liste des modèles
            ollama.list()
            return True
        except Exception:
            return False
    
    @staticmethod
    def get_models_via_command() -> List[str]:
        """Utilise 'ollama list' pour récupérer les modèles installés."""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                if len(lines) <= 1:  # Seulement header ou vide
                    logger.info("Commande 'ollama list' réussie mais aucun modèle trouvé")
                    return []
                    
                models = []
                for line in lines[1:]:  # Skip header
                    if line.strip():
                        parts = line.split()
                        if parts:
                            model_name = parts[0]  # Premier élément = nom du modèle
                            models.append(model_name)
                
                if models:
                    logger.info(f"Modèles trouvés: {', '.join(models)}")
                return models
            else:
                logger.error(f"Erreur 'ollama list': {result.stderr}")
                return []
                
        except subprocess.TimeoutExpired:
            logger.error("Timeout lors de 'ollama list'")
            return []
        except FileNotFoundError:
            logger.error("Commande 'ollama' introuvable")
            return []
        except Exception as e:
            logger.error(f"Erreur exécution 'ollama list': {e}")
            return []
    
    @staticmethod
    def get_available_models() -> List[Dict[str, Any]]:
        """Get list of available Ollama models using subprocess."""
        # Utiliser directement subprocess avec ollama list
        command_models = OllamaTranslationService.get_models_via_command()
        if command_models:
            models_data = []
            for model_name in command_models:
                models_data.append({
                    'name': model_name,
                    'size': 0,
                    'digest': '',
                    'modified_at': ''
                })
            logger.info(f"✅ {len(models_data)} modèles via 'ollama list'")
            return models_data
            
        logger.warning("Aucun modèle trouvé")
        return []
    
    @staticmethod
    def get_model_names() -> List[str]:
        """Get list of available model names."""
        try:
            models = OllamaTranslationService.get_available_models()
            if models:
                model_names = [model['name'] for model in models if 'name' in model]
                if model_names:
                    logger.info(f"Modèles disponibles: {', '.join(model_names[:3])}" + 
                              (f" (+{len(model_names)-3})" if len(model_names) > 3 else ""))
                    return model_names
                    
            logger.warning("Aucun modèle installé - utilisez 'ollama pull gemma3:12b'")
            return ["gemma3:12b"]
                
        except Exception as e:
            logger.error(f"Erreur récupération modèles: {e}")
            return ["gemma3:12b"]
    
# Installation de modèles supprimée - utiliser ollama pull manuellement