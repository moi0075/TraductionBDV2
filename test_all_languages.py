#!/usr/bin/env python3
"""
Script de test automatisé pour vérifier l'OCR et la traduction sur toutes les langues supportées.
Génère des images de test avec du texte dans chaque langue et vérifie la détection + traduction.
"""

import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import json
from datetime import datetime

# Ajouter le dossier src au path pour les imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import ApplicationConfig
from src.pipeline import MangaTranslationPipeline


class LanguageTestSuite:
    def __init__(self):
        self.config = ApplicationConfig()
        
        # Test phrases dans chaque langue avec traduction française attendue
        self.test_phrases = {
            "fr": {
                "text": "Bonjour! Comment allez-vous aujourd'hui?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "en": {
                "text": "Hello! How are you doing today?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "es": {
                "text": "¡Hola! ¿Cómo estás hoy?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "de": {
                "text": "Hallo! Wie geht es dir heute?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "it": {
                "text": "Ciao! Come stai oggi?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "pt": {
                "text": "Olá! Como você está hoje?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "ru": {
                "text": "Привет! Как дела сегодня?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "ja": {
                "text": "こんにちは！今日はいかがですか？",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "NotoSansCJK-Regular.ttc"
            },
            "ko": {
                "text": "안녕하세요! 오늘 어떻게 지내세요?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "NotoSansCJK-Regular.ttc"
            },
            "zh": {
                "text": "你好！你今天怎么样？",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "NotoSansCJK-Regular.ttc"
            },
            "ar": {
                "text": "مرحبا! كيف حالك اليوم؟",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "hi": {
                "text": "नमस्ते! आज आप कैसे हैं?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            },
            "th": {
                "text": "สวัสดี! วันนี้เป็นอย่างไรบ้าง?",
                "expected_fr": "Bonjour! Comment allez-vous aujourd'hui?",
                "font_name": "arial.ttf"
            }
        }
        
        # OCR model mapping (repris de la GUI)
        self.language_to_ocr_model = {
            "fr": "fr",
            "en": "en", 
            "es": "fr",
            "de": "fr",
            "it": "fr",
            "pt": "fr",
            "ru": "fr",
            "ja": "japan",
            "ko": "korean",
            "zh": "ch",
            "ar": "fr",
            "hi": "fr",
            "th": "fr"
        }
        
        # Dossiers de test
        self.test_dir = Path("test_images")
        self.results_dir = Path("test_results")
        
        # Créer les dossiers
        self.test_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        
        print(f"🧪 SUITE DE TESTS - Initialisation")
        print(f"📁 Images de test: {self.test_dir}")
        print(f"📁 Résultats: {self.results_dir}")
    
    def get_system_font(self, preferred_font="arial.ttf", size=24):
        """Obtient une police système disponible."""
        try:
            # Essayer la police préférée
            return ImageFont.truetype(preferred_font, size)
        except (OSError, IOError):
            # Fallbacks pour différents systèmes
            fallback_fonts = [
                # Windows
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/calibri.ttf", 
                "C:/Windows/Fonts/tahoma.ttf",
                # CJK fonts for Asian languages
                "C:/Windows/Fonts/msgothic.ttc",
                "C:/Windows/Fonts/malgun.ttf",
                "C:/Windows/Fonts/simsun.ttc",
                # Linux
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                # macOS
                "/System/Library/Fonts/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc"
            ]
            
            for font_path in fallback_fonts:
                try:
                    if Path(font_path).exists():
                        return ImageFont.truetype(font_path, size)
                except (OSError, IOError):
                    continue
            
            # Fallback final : police par défaut
            return ImageFont.load_default()
    
    def generate_test_image(self, language_code: str, text: str, image_path: Path):
        """Génère une image de test avec le texte dans la langue spécifiée."""
        try:
            # Créer une image blanche 800x200
            img = Image.new('RGB', (800, 200), 'white')
            draw = ImageDraw.Draw(img)
            
            # Obtenir une police appropriée
            font_info = self.test_phrases.get(language_code, {})
            font_name = font_info.get("font_name", "arial.ttf")
            
            font = self.get_system_font(font_name, size=32)
            
            # Calculer la position pour centrer le texte
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            x = (800 - text_width) // 2
            y = (200 - text_height) // 2
            
            # Dessiner le texte en noir
            draw.text((x, y), text, fill='black', font=font)
            
            # Ajouter un petit label avec le code de langue
            label_font = self.get_system_font(size=16)
            draw.text((10, 10), f"Lang: {language_code.upper()}", fill='gray', font=label_font)
            
            # Sauvegarder l'image
            img.save(image_path)
            print(f"  📄 Image générée: {image_path.name}")
            return True
            
        except Exception as e:
            print(f"  ❌ Erreur génération image {language_code}: {e}")
            return False
    
    def test_single_language(self, language_code: str) -> dict:
        """Teste une seule langue (OCR + traduction)."""
        print(f"\n🔍 TEST: {language_code.upper()}")
        
        result = {
            "language": language_code,
            "ocr_model": self.language_to_ocr_model.get(language_code, "fr"),
            "original_text": self.test_phrases[language_code]["text"],
            "expected_translation": self.test_phrases[language_code]["expected_fr"],
            "success": False,
            "ocr_detected": False,
            "ocr_text": "",
            "translation_success": False,
            "translated_text": "",
            "error": None,
            "processing_time": 0
        }
        
        start_time = time.time()
        
        try:
            # 1. Générer l'image de test
            image_path = self.test_dir / f"test_{language_code}.png"
            if not self.generate_test_image(language_code, result["original_text"], image_path):
                result["error"] = "Image generation failed"
                return result
            
            # 2. Configurer le pipeline pour cette langue
            self.config.translation.source_language = language_code
            self.config.translation.target_language = "fr"
            self.config.ocr.language = result["ocr_model"]
            
            print(f"  🔧 Configuration: {language_code} → fr, OCR: {result['ocr_model']}")
            
            # 3. Créer le pipeline
            pipeline = MangaTranslationPipeline(self.config)
            
            # 4. Charger et traiter l'image
            image_array, scale_factor = pipeline.image_processor.load_image_as_numpy(
                image_path, 
                self.config.image_processing.max_image_size
            )
            
            # 5. OCR
            print(f"  🔍 Test OCR avec modèle: {result['ocr_model']}")
            clusters = pipeline.ocr_service.process_image(
                image_array,
                self.config.image_processing.cluster_margin_factor
            )
            
            if clusters and len(clusters) > 0:
                result["ocr_detected"] = True
                # Combiner tout le texte détecté
                detected_texts = []
                for cluster in clusters:
                    detected_texts.append(cluster.combined_text)
                result["ocr_text"] = " ".join(detected_texts)
                
                print(f"  ✅ OCR détecté: '{result['ocr_text']}'")
                
                # 6. Traduction
                print(f"  🔤 Test traduction: {language_code} → fr")
                texts = [cluster.combined_text for cluster in clusters]
                
                translation_results = pipeline.translation_service.translate_batch(
                    texts,
                    language_code,
                    "fr"
                )
                
                if translation_results and len(translation_results) > 0:
                    result["translation_success"] = True
                    # Combiner toutes les traductions
                    translations = []
                    for tr_result in translation_results:
                        translations.append(tr_result.translated_text)
                    result["translated_text"] = " ".join(translations)
                    
                    print(f"  ✅ Traduction: '{result['translated_text']}'")
                    result["success"] = True
                else:
                    result["error"] = "Translation failed"
                    print(f"  ❌ Traduction échouée")
            else:
                result["error"] = "No text detected by OCR"
                print(f"  ❌ Aucun texte détecté par OCR")
                
        except Exception as e:
            result["error"] = str(e)
            print(f"  ❌ Erreur: {e}")
        
        finally:
            result["processing_time"] = time.time() - start_time
            print(f"  ⏱️ Temps: {result['processing_time']:.2f}s")
        
        return result
    
    def run_full_test_suite(self) -> dict:
        """Lance la suite de tests complète."""
        print("🚀 DÉMARRAGE DE LA SUITE DE TESTS COMPLÈTE")
        print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🔢 Langues à tester: {len(self.test_phrases)}")
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "total_languages": len(self.test_phrases),
            "test_results": [],
            "summary": {
                "successful_tests": 0,
                "failed_tests": 0,
                "ocr_successful": 0,
                "translation_successful": 0,
                "total_time": 0
            }
        }
        
        suite_start_time = time.time()
        
        # Tester chaque langue
        for lang_code in self.test_phrases.keys():
            test_result = self.test_single_language(lang_code)
            results["test_results"].append(test_result)
            
            # Mettre à jour les statistiques
            if test_result["success"]:
                results["summary"]["successful_tests"] += 1
            else:
                results["summary"]["failed_tests"] += 1
                
            if test_result["ocr_detected"]:
                results["summary"]["ocr_successful"] += 1
                
            if test_result["translation_success"]:
                results["summary"]["translation_successful"] += 1
        
        results["summary"]["total_time"] = time.time() - suite_start_time
        
        # Sauvegarder les résultats
        self.save_test_results(results)
        
        # Afficher le résumé
        self.print_summary(results)
        
        return results
    
    def save_test_results(self, results: dict):
        """Sauvegarde les résultats de test."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Résultats JSON détaillés
        json_path = self.results_dir / f"test_results_{timestamp}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Rapport texte lisible
        report_path = self.results_dir / f"test_report_{timestamp}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("RAPPORT DE TEST - DÉTECTION OCR ET TRADUCTION\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Date: {results['timestamp']}\n")
            f.write(f"Langues testées: {results['total_languages']}\n\n")
            
            f.write("RÉSULTATS DÉTAILLÉS:\n")
            f.write("-" * 30 + "\n")
            
            for result in results["test_results"]:
                f.write(f"\n🌍 LANGUE: {result['language'].upper()}\n")
                f.write(f"   Modèle OCR: {result['ocr_model']}\n")
                f.write(f"   Texte original: {result['original_text']}\n")
                f.write(f"   OCR détecté: {'✅' if result['ocr_detected'] else '❌'}\n")
                if result['ocr_detected']:
                    f.write(f"   Texte OCR: {result['ocr_text']}\n")
                f.write(f"   Traduction: {'✅' if result['translation_success'] else '❌'}\n")
                if result['translation_success']:
                    f.write(f"   Texte traduit: {result['translated_text']}\n")
                f.write(f"   Succès global: {'✅' if result['success'] else '❌'}\n")
                if result['error']:
                    f.write(f"   Erreur: {result['error']}\n")
                f.write(f"   Temps: {result['processing_time']:.2f}s\n")
            
            # Résumé
            summary = results["summary"]
            f.write(f"\nRÉSUMÉ:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Tests réussis: {summary['successful_tests']}/{results['total_languages']}\n")
            f.write(f"OCR réussi: {summary['ocr_successful']}/{results['total_languages']}\n")
            f.write(f"Traduction réussie: {summary['translation_successful']}/{results['total_languages']}\n")
            f.write(f"Temps total: {summary['total_time']:.2f}s\n")
            
        print(f"\n📊 Résultats sauvegardés:")
        print(f"  📄 JSON: {json_path}")
        print(f"  📄 Rapport: {report_path}")
    
    def print_summary(self, results: dict):
        """Affiche un résumé des résultats."""
        print("\n" + "=" * 60)
        print("📊 RÉSUMÉ DE LA SUITE DE TESTS")
        print("=" * 60)
        
        summary = results["summary"]
        total = results["total_languages"]
        
        print(f"🌍 Langues testées: {total}")
        print(f"✅ Tests réussis: {summary['successful_tests']}/{total} ({summary['successful_tests']/total*100:.1f}%)")
        print(f"❌ Tests échoués: {summary['failed_tests']}/{total} ({summary['failed_tests']/total*100:.1f}%)")
        print(f"🔍 OCR réussi: {summary['ocr_successful']}/{total} ({summary['ocr_successful']/total*100:.1f}%)")
        print(f"🔤 Traduction réussie: {summary['translation_successful']}/{total} ({summary['translation_successful']/total*100:.1f}%)")
        print(f"⏱️ Temps total: {summary['total_time']:.2f}s")
        print(f"📊 Temps moyen par langue: {summary['total_time']/total:.2f}s")
        
        # Langues échouées
        failed_langs = []
        for result in results["test_results"]:
            if not result["success"]:
                failed_langs.append(f"{result['language']} ({result['error']})")
        
        if failed_langs:
            print(f"\n❌ Langues échouées:")
            for lang_error in failed_langs:
                print(f"  • {lang_error}")
        
        print("=" * 60)


def main():
    """Fonction principale."""
    print("🧪 SUITE DE TESTS - DÉTECTION ET TRADUCTION MULTILINGUE")
    print("Génère des images de test et vérifie l'OCR + traduction pour toutes les langues")
    
    try:
        # Créer et lancer la suite de tests
        test_suite = LanguageTestSuite()
        results = test_suite.run_full_test_suite()
        
        # Résultat final
        if results["summary"]["failed_tests"] == 0:
            print("\n🎉 TOUS LES TESTS RÉUSSIS!")
        else:
            print(f"\n⚠️ {results['summary']['failed_tests']} test(s) échoué(s)")
        
        print("🔍 Consultez les fichiers de résultats pour plus de détails.")
        
    except Exception as e:
        print(f"❌ Erreur fatale dans la suite de tests: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()