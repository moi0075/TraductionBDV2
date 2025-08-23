#!/usr/bin/env python3
"""
Interface graphique avec menu hiérarchique et sélection en cascade.
Arbre déployable : Manga → Chapitres → Images avec sélection cascade.
"""

import tkinter as tk
from tkinter import ttk

import sys
import threading
import time
import re
from pathlib import Path
from tkinter import filedialog, messagebox
import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import ApplicationConfig, get_image_files_from_directory
from src.pipeline import MangaTranslationPipeline

class HierarchicalMangaTranslator:
    def __init__(self):
        self.root = tk.Tk()
        self.setup_window()
        self.setup_variables()
        self.setup_ui()
        self.setup_pipeline()
    
    def natural_sort_key(self, filename: str):
        """Génère une clé de tri naturel pour les noms de fichiers (page1, page2, ..., page10)."""
        try:
            return [int(text) if text.isdigit() else text.lower() 
                   for text in re.split(r'(\d+)', filename)]
        except Exception:
            return [filename.lower()]
        
    def setup_window(self):
        """Configure la fenêtre principale."""
        self.root.title("🎌 Manga Translator Pro - Menu Hiérarchique")
        self.root.geometry("1400x900")
        self.root.minsize(1300, 800)
        self.root.configure(bg='#2b2b2b')
        
        # Style pour thème sombre
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Couleurs sombres
        self.colors = {
            'bg_primary': '#2b2b2b',
            'bg_secondary': '#3d3d3d',
            'bg_tertiary': '#4d4d4d',
            'accent_blue': '#0078d4',
            'accent_green': '#16a085',
            'accent_red': '#e74c3c',
            'text_primary': '#ffffff',
            'text_secondary': '#b0b0b0',
        }
        
        # Configuration du style sombre
        self.configure_dark_style()
        
    def configure_dark_style(self):
        """Configure le style sombre pour tous les widgets."""
        self.style.configure('Dark.TFrame', background=self.colors['bg_secondary'])
        self.style.configure('Dark.TLabel', background=self.colors['bg_secondary'], 
                           foreground=self.colors['text_primary'], font=('Segoe UI', 10))
        self.style.configure('Title.TLabel', background=self.colors['bg_primary'],
                           foreground=self.colors['text_primary'], font=('Segoe UI', 18, 'bold'))
        self.style.configure('Header.TLabel', background=self.colors['bg_secondary'],
                           foreground=self.colors['text_primary'], font=('Segoe UI', 12, 'bold'))
        self.style.configure('Dark.TButton', background=self.colors['accent_blue'],
                           foreground='white', font=('Segoe UI', 10, 'bold'))
        self.style.configure('Success.TButton', background=self.colors['accent_green'],
                           foreground='white', font=('Segoe UI', 10, 'bold'))
        self.style.configure('Danger.TButton', background=self.colors['accent_red'],
                           foreground='white', font=('Segoe UI', 10, 'bold'))
        
        # TreeView sombre
        self.style.configure('Dark.Treeview', background=self.colors['bg_tertiary'],
                           foreground=self.colors['text_primary'], 
                           fieldbackground=self.colors['bg_tertiary'],
                           borderwidth=0, font=('Segoe UI', 10))
        self.style.configure('Dark.Treeview.Heading', background=self.colors['bg_secondary'],
                           foreground=self.colors['text_primary'], font=('Segoe UI', 11, 'bold'))
        
        # Checkbox sombre
        self.style.configure('Dark.TCheckbutton', background=self.colors['bg_secondary'],
                           foreground=self.colors['text_primary'], font=('Segoe UI', 10))
        
    def setup_variables(self):
        """Initialise les variables."""
        self.input_dir = tk.StringVar(value="inputs/scans")
        self.output_dir = tk.StringVar(value="outputs")
        self.selected_model = tk.StringVar(value="gemma3:12b")  # Modèle par défaut
        self._last_model = "gemma3:12b"  # Pour détecter les changements
        self.selected_ocr_filter_model = tk.StringVar(value="gemma3:12b")  # Modèle OCR filter
        self._last_ocr_filter_model = "gemma3:12b"  # Pour détecter les changements
        self.enable_ocr_filter = tk.BooleanVar(value=False)  # Filtrage OCR désactivé par défaut
        
        # Langues de traduction
        self.source_language = tk.StringVar(value="auto")  # Langue source
        self.target_language = tk.StringVar(value="fr")    # Langue cible
        
        # Modèle OCR sélectionné
        self.selected_ocr_model = tk.StringVar(value="fr")  # Modèle OCR par défaut
        
        self.current_context = ""  # Contexte détecté pour le manga sélectionné
        self.processing = False
        self.progress_var = tk.DoubleVar()
        self.status_var = tk.StringVar(value="Prêt - Sélection hiérarchique en cascade")
        
        # Stockage hiérarchique
        self.tree_data = {}  # Structure: manga -> chapitres -> images
        self.selection_count = {"manga": 0, "chapitres": 0, "images": 0}
        
    def setup_ui(self):
        """Crée l'interface utilisateur hiérarchique."""
        # Notebook pour les onglets
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=15, pady=15)
        
        # Onglet 1: Traduction
        self.create_translation_tab()
        
        # Onglet 2: Conversion CBZ
        self.create_cbz_tab()
    
    def create_translation_tab(self):
        """Crée l'onglet de traduction."""
        translation_frame = ttk.Frame(self.notebook, style='Dark.TFrame')
        self.notebook.add(translation_frame, text="🎌 Traduction")
        
        # Header
        self.create_header(translation_frame)
        
        # Configuration (source + output)
        self.create_config_section(translation_frame)
        
        # Zone principale avec arbre hiérarchique (sélection cascade uniquement)
        self.create_hierarchical_section(translation_frame)
        
        # Contrôles et aperçu
        self.create_controls_section(translation_frame)
        
        # Progress
        self.create_progress_section(translation_frame)
        
    def create_cbz_tab(self):
        """Crée l'onglet de conversion CBZ."""
        cbz_frame = ttk.Frame(self.notebook, style='Dark.TFrame')
        self.notebook.add(cbz_frame, text="📦 Conversion CBZ")
        
        # Variables pour CBZ
        self.cbz_input_dir = tk.StringVar(value="outputs/translated_chapter")
        self.cbz_output_dir = tk.StringVar(value="outputs/cbz_output")
        self.cbz_processing = False
        self.cbz_progress_var = tk.DoubleVar()
        self.cbz_status_var = tk.StringVar(value="Prêt - Conversion d'images en CBZ")
        
        # Header CBZ
        self.create_cbz_header(cbz_frame)
        
        # Configuration CBZ
        self.create_cbz_config_section(cbz_frame)
        
        # Aperçu structure
        self.create_cbz_preview_section(cbz_frame)
        
        # Contrôles CBZ
        self.create_cbz_controls_section(cbz_frame)
        
        # Progress CBZ
        self.create_cbz_progress_section(cbz_frame)
        
    def create_cbz_header(self, parent):
        """Crée l'en-tête de l'onglet CBZ."""
        header_frame = ttk.Frame(parent, style='Dark.TFrame')
        header_frame.pack(fill="x", pady=(15, 20))
        
        title_label = ttk.Label(header_frame, text="📦 Conversion CBZ - Images → Archives CBZ", 
                              style='Title.TLabel')
        title_label.pack(side="left")
        
        version_label = ttk.Label(header_frame, text="v2.0 - Conversion par Chapitre", 
                                style='Dark.TLabel', foreground=self.colors['accent_blue'])
        version_label.pack(side="right")
        
    def create_cbz_config_section(self, parent):
        """Crée la section de configuration CBZ."""
        config_frame = ttk.LabelFrame(parent, text="📁 Configuration CBZ", 
                                    style='Dark.TFrame', padding=15)
        config_frame.pack(fill="x", pady=(0, 15))
        
        # Input directory (images traduites)
        input_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        input_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(input_frame, text="📂 Dossier Images Traduites:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.cbz_input_entry = ttk.Entry(input_frame, textvariable=self.cbz_input_dir, 
                                       font=('Consolas', 11), width=40)
        self.cbz_input_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        ttk.Button(input_frame, text="📂 Parcourir", 
                  command=self.browse_cbz_input_dir, style='Dark.TButton').pack(side="right", padx=(0, 10))
        
        ttk.Button(input_frame, text="🔄 Scanner", 
                  command=self.scan_cbz_structure, style='Success.TButton').pack(side="right")
        
        # Output directory (archives CBZ)
        output_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        output_frame.pack(fill="x")
        
        ttk.Label(output_frame, text="📦 Dossier Sortie CBZ:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.cbz_output_entry = ttk.Entry(output_frame, textvariable=self.cbz_output_dir, 
                                        font=('Consolas', 11), width=40)
        self.cbz_output_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        ttk.Button(output_frame, text="📂 Parcourir", 
                  command=self.browse_cbz_output_dir, style='Dark.TButton').pack(side="right")
                  
    def create_cbz_preview_section(self, parent):
        """Crée la section d'aperçu de la structure."""
        preview_frame = ttk.LabelFrame(parent, text="📋 Structure Détectée", 
                                     style='Dark.TFrame', padding=15)
        preview_frame.pack(fill="both", expand=True, pady=(0, 15))
        
        # Liste des chapitres détectés
        self.cbz_preview_text = tk.Text(preview_frame, height=12, 
                                      bg=self.colors['bg_tertiary'], 
                                      fg=self.colors['text_primary'],
                                      font=('Consolas', 9), relief="flat")
        
        # Scrollbar pour le text
        cbz_scrollbar = ttk.Scrollbar(preview_frame, orient="vertical", command=self.cbz_preview_text.yview)
        self.cbz_preview_text.configure(yscrollcommand=cbz_scrollbar.set)
        
        self.cbz_preview_text.pack(side="left", fill="both", expand=True)
        cbz_scrollbar.pack(side="right", fill="y")
        
    def create_cbz_controls_section(self, parent):
        """Crée la section des contrôles CBZ."""
        controls_frame = ttk.Frame(parent, style='Dark.TFrame')
        controls_frame.pack(fill="x", pady=(0, 15))
        
        # Info à gauche
        info_frame = ttk.Frame(controls_frame, style='Dark.TFrame')
        info_frame.pack(side="left", fill="x", expand=True)
        
        self.cbz_info_label = ttk.Label(info_frame, text="Prêt pour conversion", 
                                      style='Header.TLabel')
        self.cbz_info_label.pack(side="left")
        
        # Boutons à droite
        button_frame = ttk.Frame(controls_frame, style='Dark.TFrame')
        button_frame.pack(side="right")
        
        self.cbz_convert_button = ttk.Button(button_frame, text="📦 CONVERTIR EN CBZ", 
                                           command=self.start_cbz_conversion, 
                                           style='Success.TButton', width=20)
        self.cbz_convert_button.pack(side="left", padx=(0, 10))
        
        self.cbz_stop_button = ttk.Button(button_frame, text="⏹️ Arrêter", 
                                        command=self.stop_cbz_conversion,
                                        style='Danger.TButton', state="disabled")
        self.cbz_stop_button.pack(side="left")
        
    def create_cbz_progress_section(self, parent):
        """Crée la section de progression CBZ."""
        progress_frame = ttk.LabelFrame(parent, text="📊 Progression CBZ", 
                                      style='Dark.TFrame', padding=10)
        progress_frame.pack(fill="x", pady=(0, 15))
        
        # Status
        status_frame = ttk.Frame(progress_frame, style='Dark.TFrame')
        status_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(status_frame, text="Status:", style='Header.TLabel').pack(side="left")
        self.cbz_status_label = ttk.Label(status_frame, textvariable=self.cbz_status_var, 
                                        style='Dark.TLabel')
        self.cbz_status_label.pack(side="left", padx=(10, 0))
        
        # Progress bar
        self.cbz_progress_bar = ttk.Progressbar(progress_frame, variable=self.cbz_progress_var, 
                                              maximum=100, length=400, mode='determinate')
        self.cbz_progress_bar.pack(fill="x")
        
    # === MÉTHODES CBZ ===
    
    def browse_cbz_input_dir(self):
        """Sélectionne le dossier d'entrée pour CBZ."""
        directory = filedialog.askdirectory(
            title="Sélectionner le dossier des images traduites",
            initialdir=self.cbz_input_dir.get()
        )
        if directory:
            self.cbz_input_dir.set(directory)
            self.scan_cbz_structure()
            
    def browse_cbz_output_dir(self):
        """Sélectionne le dossier de sortie pour CBZ."""
        directory = filedialog.askdirectory(
            title="Sélectionner le dossier de sortie CBZ",
            initialdir=self.cbz_output_dir.get()
        )
        if directory:
            self.cbz_output_dir.set(directory)
            
    def scan_cbz_structure(self):
        """Scanne la structure du dossier pour détecter les chapitres."""
        try:
            input_path = Path(self.cbz_input_dir.get())
            if not input_path.exists():
                self.cbz_preview_text.delete("1.0", "end")
                self.cbz_preview_text.insert("1.0", "❌ Dossier d'entrée introuvable")
                self.cbz_info_label.configure(text="Dossier introuvable")
                return
                
            # Scanner la structure hiérarchique
            structure_info = "📋 STRUCTURE DÉTECTÉE:\n\n"
            structure_info += f"📂 Source: {input_path}\n"
            structure_info += f"📦 Sortie: {self.cbz_output_dir.get()}/cbz_output\n\n"
            
            manga_count = 0
            chapter_count = 0
            total_images = 0
            
            # Parcourir manga/chapitres
            manga_dirs = [d for d in input_path.iterdir() if d.is_dir()]
            if not manga_dirs:
                structure_info += "❌ Aucun manga trouvé\n"
            else:
                for manga_dir in sorted(manga_dirs, key=lambda x: self.natural_sort_key(x.name)):
                    manga_count += 1
                    structure_info += f"📚 {manga_dir.name}\n"
                    
                    chapter_dirs = [d for d in manga_dir.iterdir() if d.is_dir()]
                    for chapter_dir in sorted(chapter_dirs, key=lambda x: self.natural_sort_key(x.name)):
                        chapter_count += 1
                        
                        # Compter les images
                        image_files = get_image_files_from_directory(chapter_dir)
                        image_count = len(image_files)
                        total_images += image_count
                        
                        structure_info += f"  📖 {chapter_dir.name} ({image_count} images)\n"
                        
                        # Montrer quelques exemples d'images
                        for i, img in enumerate(sorted(image_files, key=lambda x: self.natural_sort_key(x.name))[:3]):
                            structure_info += f"    🖼️ {img.name}\n"
                        if image_count > 3:
                            structure_info += f"    ... et {image_count-3} autres\n"
                        structure_info += "\n"
                    
                    if not chapter_dirs:
                        structure_info += "  ❌ Aucun chapitre trouvé\n\n"
            
            structure_info += f"\n📊 RÉSUMÉ:\n"
            structure_info += f"• {manga_count} manga(s)\n"
            structure_info += f"• {chapter_count} chapitre(s) \n"
            structure_info += f"• {total_images} images au total\n"
            structure_info += f"• {chapter_count} fichiers CBZ seront créés\n"
            
            self.cbz_preview_text.delete("1.0", "end")
            self.cbz_preview_text.insert("1.0", structure_info)
            
            info_text = f"{manga_count} manga, {chapter_count} chapitres, {total_images} images"
            self.cbz_info_label.configure(text=info_text)
            
            self.cbz_log(f"Structure scannée: {chapter_count} chapitres détectés")
            
        except Exception as e:
            self.cbz_preview_text.delete("1.0", "end")
            self.cbz_preview_text.insert("1.0", f"❌ Erreur lors du scan: {e}")
            self.cbz_info_label.configure(text="Erreur de scan")
            self.cbz_log(f"Erreur scan: {e}")
            
    def start_cbz_conversion(self):
        """Démarre la conversion en CBZ."""
        if self.cbz_processing:
            return
            
        # Validation
        input_path = Path(self.cbz_input_dir.get())
        if not input_path.exists():
            messagebox.showerror("Erreur", "Dossier d'entrée introuvable")
            return
            
        # Créer dossier de sortie s'il n'existe pas
        output_path = Path(self.cbz_output_dir.get())
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Démarrer traitement
        self.cbz_processing = True
        self._update_cbz_ui_state(processing=True)
        
        thread = threading.Thread(target=self._process_cbz_conversion, daemon=True)
        thread.start()
        
    def _update_cbz_ui_state(self, processing: bool):
        """Met à jour l'état de l'interface CBZ."""
        if processing:
            self.cbz_convert_button.configure(state="disabled", text="🔄 CONVERSION...")
            self.cbz_stop_button.configure(state="normal")
        else:
            self.cbz_convert_button.configure(state="normal", text="📦 CONVERTIR EN CBZ")
            self.cbz_stop_button.configure(state="disabled")
            
    def _process_cbz_conversion(self):
        """Traite la conversion CBZ."""
        try:
            input_path = Path(self.cbz_input_dir.get())
            output_path = Path(self.cbz_output_dir.get())
            
            # Créer le dossier cbz_output s'il n'existe pas
            cbz_output_dir = output_path / "cbz_output"
            cbz_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialiser FileManager pour CBZ
            from src.core import FileManager
            file_manager = FileManager(cbz_output_dir)
            
            # Collecter tous les chapitres
            all_chapters = []
            for manga_dir in input_path.iterdir():
                if not manga_dir.is_dir():
                    continue
                    
                for chapter_dir in manga_dir.iterdir():
                    if not chapter_dir.is_dir():
                        continue
                        
                    # Vérifier qu'il y a des images
                    image_files = get_image_files_from_directory(chapter_dir)
                    if image_files:
                        # Créer le dossier manga dans cbz_output s'il n'existe pas
                        manga_cbz_dir = cbz_output_dir / manga_dir.name
                        manga_cbz_dir.mkdir(parents=True, exist_ok=True)
                        
                        cbz_output_path = manga_cbz_dir / f"{chapter_dir.name}.cbz"
                        all_chapters.append((chapter_dir, cbz_output_path))
            
            if not all_chapters:
                self.cbz_log("❌ Aucun chapitre avec images trouvé")
                return
                
            self.cbz_log(f"📦 Conversion de {len(all_chapters)} chapitres en CBZ...")
            
            # Convertir chaque chapitre
            for i, (chapter_dir, cbz_path) in enumerate(all_chapters):
                if not self.cbz_processing:
                    break
                    
                try:
                    self.root.after(0, lambda c=chapter_dir.name: 
                                  self.cbz_log(f"Conversion: {c}"))
                    
                    # Créer CBZ
                    result_path = file_manager.create_cbz_archive(chapter_dir, cbz_path)
                    
                    if result_path:
                        self.root.after(0, lambda c=chapter_dir.name: 
                                      self.cbz_log(f"✅ {c}.cbz créé"))
                    else:
                        self.root.after(0, lambda c=chapter_dir.name: 
                                      self.cbz_log(f"❌ Échec {c}"))
                        
                    # Mettre à jour la progression
                    progress = ((i + 1) / len(all_chapters)) * 100
                    self.root.after(0, lambda p=progress: self.cbz_progress_var.set(p))
                    
                except Exception as e:
                    self.root.after(0, lambda c=chapter_dir.name, e=str(e): 
                                  self.cbz_log(f"❌ Erreur {c}: {e}"))
                    continue
            
            # Terminer
            self.root.after(0, lambda: self.cbz_progress_var.set(100))
            self.cbz_log(f"✨ Conversion terminée: {len(all_chapters)} CBZ créés!")
            
        except Exception as e:
            self.cbz_log(f"❌ Erreur générale: {e}")
            
        finally:
            self.cbz_processing = False
            self.root.after(0, lambda: self._update_cbz_ui_state(processing=False))
            self.root.after(0, lambda: self.cbz_progress_var.set(0))
            
    def stop_cbz_conversion(self):
        """Arrête la conversion CBZ."""
        self.cbz_processing = False
        self.cbz_log("⏹️ Arrêt demandé...")
        
    def cbz_log(self, message: str):
        """Log spécialisé pour CBZ."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        try:
            print(f"[CBZ {timestamp}] {message}")
        except UnicodeEncodeError:
            clean_message = message.encode('ascii', 'ignore').decode('ascii')
            print(f"[CBZ {timestamp}] {clean_message}")
        
        display_msg = message[:60] + "..." if len(message) > 60 else message
        self.cbz_status_var.set(display_msg)
        
    def create_header(self, parent):
        """Crée l'en-tête."""
        header_frame = ttk.Frame(parent, style='Dark.TFrame')
        header_frame.pack(fill="x", pady=(0, 20))
        
        title_label = ttk.Label(header_frame, text="🎌 Manga Translator Pro - Sélection Cascade", 
                              style='Title.TLabel')
        title_label.pack(side="left")
        
        version_label = ttk.Label(header_frame, text="v2.0 - Menu Hiérarchique", 
                                style='Dark.TLabel', foreground=self.colors['accent_blue'])
        version_label.pack(side="right")
        
    def create_config_section(self, parent):
        """Crée la section de configuration (input + output)."""
        config_frame = ttk.LabelFrame(parent, text="📁 Configuration des Dossiers", 
                                    style='Dark.TFrame', padding=15)
        config_frame.pack(fill="x", pady=(0, 15))
        
        # Input directory
        input_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        input_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(input_frame, text="📂 Dossier Source:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_dir, 
                                   font=('Consolas', 11), width=40)
        self.input_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        ttk.Button(input_frame, text="📂 Parcourir", 
                  command=self.browse_input_dir, style='Dark.TButton').pack(side="right", padx=(0, 10))
        
        ttk.Button(input_frame, text="🔄 Actualiser", 
                  command=self.refresh_tree_data, style='Success.TButton').pack(side="right")
        
        # Output directory
        output_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        output_frame.pack(fill="x")
        
        ttk.Label(output_frame, text="📁 Dossier Sortie:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.output_entry = ttk.Entry(output_frame, textvariable=self.output_dir, 
                                    font=('Consolas', 11), width=40)
        self.output_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        ttk.Button(output_frame, text="📂 Parcourir", 
                  command=self.browse_output_dir, style='Dark.TButton').pack(side="right")
        
        # Model selection
        model_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        model_frame.pack(fill="x", pady=(10, 0))
        
        ttk.Label(model_frame, text="🤖 Modèle Ollama:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.model_combo = ttk.Combobox(model_frame, textvariable=self.selected_model,
                                       font=('Consolas', 11), width=30, state="readonly")
        self.model_combo.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        # Bind pour détecter les changements de modèle
        self.model_combo.bind('<<ComboboxSelected>>', self.on_model_changed)
        
        ttk.Button(model_frame, text="🗑️ Vider Cache", 
                  command=self.clear_translation_cache, style='Danger.TButton').pack(side="right", padx=(0, 5))
        ttk.Button(model_frame, text="🔄 Actualiser", 
                  command=self.refresh_models, style='Success.TButton').pack(side="right")
        
        # OCR Filter option
        filter_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        filter_frame.pack(fill="x", pady=(10, 0))
        
        ttk.Label(filter_frame, text="🔍 Filtrage OCR:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.ocr_filter_check = ttk.Checkbutton(filter_frame, 
                                              text="Utiliser le LLM pour filtrer les artefacts OCR",
                                              variable=self.enable_ocr_filter,
                                              style='Dark.TCheckbutton',
                                              command=self.on_ocr_filter_toggled)
        self.ocr_filter_check.pack(side="left", padx=(0, 10))
        
        # Info sur le filtrage
        filter_info = ttk.Label(filter_frame, 
                              text="(Filtre les symboles parasites détectés par l'OCR)",
                              style='Dark.TLabel', 
                              foreground=self.colors['text_secondary'],
                              font=('Segoe UI', 9))
        filter_info.pack(side="left")
        
        # OCR Filter model selection (shown only when filter is enabled)
        ocr_model_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        ocr_model_frame.pack(fill="x", pady=(5, 0))
        
        
        ttk.Label(ocr_model_frame, text="    🤖 Modèle OCR Filter:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 10))
        
        self.ocr_filter_model_combo = ttk.Combobox(ocr_model_frame, textvariable=self.selected_ocr_filter_model,
                                                   font=('Consolas', 11), width=30, state="readonly")
        self.ocr_filter_model_combo.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        # Bind pour détecter les changements de modèle OCR
        self.ocr_filter_model_combo.bind('<<ComboboxSelected>>', self.on_ocr_filter_model_changed)
        
        ttk.Button(ocr_model_frame, text="🔄 Actualiser", 
                  command=self.refresh_ocr_filter_models, style='Success.TButton').pack(side="right")
        
        # Store reference to frame for show/hide
        self.ocr_model_frame = ocr_model_frame
        
        # Language selection
        language_frame = ttk.Frame(config_frame, style='Dark.TFrame')
        language_frame.pack(fill="x", pady=(10, 0))
        
        # Store reference to language frame for positioning
        self.language_frame = language_frame
        
        # Mapping des langues vers modèles OCR PaddleOCR
        self.language_to_ocr_model = {
            "auto": "fr",    # Auto-détection utilise français par défaut
            "fr": "fr",     # Français → OCR Latin (fr)
            "en": "en",     # Anglais → OCR Anglais (en) 
            "es": "fr",     # Espagnol → OCR Latin (fr)
            "de": "fr",     # Allemand → OCR Latin (fr)
            "it": "fr",     # Italien → OCR Latin (fr)
            "pt": "fr",     # Portugais → OCR Latin (fr)
            "ru": "fr",     # Russe → OCR Latin (fr) - peut détecter cyrillique
            "ja": "japan",  # Japonais → OCR Japonais (japan)
            "ko": "korean", # Coréen → OCR Coréen (korean)
            "zh": "ch",     # Chinois → OCR Chinois (ch)
            "ar": "fr",     # Arabe → OCR Latin (fr) - fallback
            "hi": "fr",     # Hindi → OCR Latin (fr) - fallback
            "th": "fr",     # Thaï → OCR Latin (fr) - fallback
            "vi": "fr",     # Vietnamien → OCR Latin (fr)
            "id": "fr",     # Indonésien → OCR Latin (fr)
            "ms": "fr",     # Malaisien → OCR Latin (fr)
            "tr": "fr",     # Turc → OCR Latin (fr)
            "pl": "fr",     # Polonais → OCR Latin (fr)
            "nl": "fr",     # Néerlandais → OCR Latin (fr)
            "sv": "fr",     # Suédois → OCR Latin (fr)
            "da": "fr",     # Danois → OCR Latin (fr)
            "no": "fr",     # Norvégien → OCR Latin (fr)
            "fi": "fr"      # Finnois → OCR Latin (fr)
        }
        
        # Langues supportées (affichage propre sans mention OCR)
        self.supported_languages = {
            "auto": "🌐 Détection automatique",
            "fr": "🇫🇷 Français", 
            "en": "🇺🇸 Anglais",
            "es": "🇪🇸 Espagnol", 
            "de": "🇩🇪 Allemand",
            "it": "🇮🇹 Italien",
            "pt": "🇵🇹 Portugais",
            "ru": "🇷🇺 Russe",
            "ja": "🇯🇵 Japonais",
            "ko": "🇰🇷 Coréen",
            "zh": "🇨🇳 Chinois",
            "ar": "🇸🇦 Arabe",
            "hi": "🇮🇳 Hindi",
            "th": "🇹🇭 Thaï",
            "vi": "🇻🇳 Vietnamien",
            "id": "🇮🇩 Indonésien",
            "ms": "🇲🇾 Malaisien",
            "tr": "🇹🇷 Turc",
            "pl": "🇵🇱 Polonais",
            "nl": "🇳🇱 Néerlandais",
            "sv": "🇸🇪 Suédois",
            "da": "🇩🇰 Danois",
            "no": "🇳🇴 Norvégien",
            "fi": "🇫🇮 Finnois"
        }
        
        ttk.Label(language_frame, text="🌍 Langues de traduction:", 
                 style='Header.TLabel').pack(side="left", padx=(0, 15))
        
        # Langue source
        source_frame = ttk.Frame(language_frame, style='Dark.TFrame')
        source_frame.pack(side="left", padx=(0, 15))
        
        ttk.Label(source_frame, text="De:", 
                 style='Dark.TLabel').pack(side="top")
        
        self.source_language_combo = ttk.Combobox(source_frame, 
                                                 font=('Segoe UI', 10), 
                                                 width=20, 
                                                 state="readonly")
        self.source_language_combo['values'] = list(self.supported_languages.values())
        self.source_language_combo.pack(side="top")
        self.source_language_combo.bind('<<ComboboxSelected>>', self.on_source_language_changed)
        
        # Flèche
        ttk.Label(language_frame, text="→", 
                 style='Header.TLabel', 
                 font=('Segoe UI', 16)).pack(side="left", padx=(5, 5))
        
        # Langue cible
        target_frame = ttk.Frame(language_frame, style='Dark.TFrame')
        target_frame.pack(side="left", padx=(0, 15))
        
        ttk.Label(target_frame, text="Vers:", 
                 style='Dark.TLabel').pack(side="top")
        
        self.target_language_combo = ttk.Combobox(target_frame, 
                                                 font=('Segoe UI', 10), 
                                                 width=20, 
                                                 state="readonly")
        # Pour la langue cible, on retire "auto" qui n'a pas de sens
        target_languages = {k: v for k, v in self.supported_languages.items() if k != "auto"}
        self.target_language_combo['values'] = list(target_languages.values())
        self.target_language_combo.pack(side="top")
        self.target_language_combo.bind('<<ComboboxSelected>>', self.on_target_language_changed)
        
        # Initialiser les valeurs par défaut
        self.source_language_combo.set(self.supported_languages["auto"])
        self.target_language_combo.set(self.supported_languages["fr"])
        
        
    def create_hierarchical_section(self, parent):
        """Crée la section avec arbre hiérarchique."""
        tree_frame = ttk.LabelFrame(parent, text="🌳 Arbre de Sélection Hiérarchique", 
                                  style='Dark.TFrame', padding=15)
        tree_frame.pack(fill="both", expand=True, pady=(0, 15))
        
        # Header avec boutons de sélection globale
        header_frame = ttk.Frame(tree_frame, style='Dark.TFrame')
        header_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(header_frame, text="💡 Cliquez pour déployer. Sélection cascade automatique.", 
                 style='Dark.TLabel').pack(side="left")
        
        button_frame = ttk.Frame(header_frame, style='Dark.TFrame')
        button_frame.pack(side="right")
        
        ttk.Button(button_frame, text="✓ Tout", width=8,
                  command=self.select_all_cascade, style='Success.TButton').pack(side="left", padx=(0, 5))
        ttk.Button(button_frame, text="✗ Rien", width=8,
                  command=self.deselect_all_cascade, style='Danger.TButton').pack(side="left", padx=(0, 5))
        ttk.Button(button_frame, text="🔄 Recharger", width=10,
                  command=self.refresh_tree_data, style='Dark.TButton').pack(side="left")
        
        # TreeView avec scrollbars
        tree_container = ttk.Frame(tree_frame, style='Dark.TFrame')
        tree_container.pack(fill="both", expand=True)
        
        # TreeView hiérarchique
        columns = ("type", "pages", "status")
        self.tree = ttk.Treeview(tree_container, columns=columns, style='Dark.Treeview', height=15)
        
        # Configuration des colonnes
        self.tree.heading("#0", text="📂 Structure Hiérarchique", anchor="w")
        self.tree.heading("type", text="Type", anchor="center")
        self.tree.heading("pages", text="Pages/Items", anchor="center")
        self.tree.heading("status", text="Statut", anchor="center")
        
        self.tree.column("#0", width=400, minwidth=300)
        self.tree.column("type", width=100, minwidth=80)
        self.tree.column("pages", width=100, minwidth=80)
        self.tree.column("status", width=100, minwidth=80)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(tree_container, orient="vertical", command=self.tree.yview)
        h_scrollbar = ttk.Scrollbar(tree_container, orient="horizontal", command=self.tree.xview)
        
        self.tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        # Pack TreeView et scrollbars
        self.tree.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")
        
        tree_container.grid_rowconfigure(0, weight=1)
        tree_container.grid_columnconfigure(0, weight=1)
        
        # Events
        self.tree.bind("<Button-1>", self.on_tree_click)
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        
        # Tags pour les couleurs
        self.tree.tag_configure("selected", background=self.colors['accent_green'], foreground="white")
        self.tree.tag_configure("manga", background=self.colors['bg_secondary'])
        self.tree.tag_configure("chapter", background=self.colors['bg_tertiary'])
        self.tree.tag_configure("image", background=self.colors['bg_primary'])
        
    def create_controls_section(self, parent):
        """Crée la section des contrôles."""
        controls_frame = ttk.Frame(parent, style='Dark.TFrame')
        controls_frame.pack(fill="x", pady=(0, 15))
        
        # Aperçu à gauche
        preview_frame = ttk.LabelFrame(controls_frame, text="🔍 Aperçu de la Sélection", 
                                     style='Dark.TFrame', padding=10)
        preview_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        self.preview_text = tk.Text(preview_frame, height=6, width=50, 
                                  bg=self.colors['bg_tertiary'], 
                                  fg=self.colors['text_primary'],
                                  font=('Consolas', 9), relief="flat")
        self.preview_text.pack(fill="both", expand=True)
        
        # Actions à droite
        action_frame = ttk.LabelFrame(controls_frame, text="⚡ Actions", 
                                    style='Dark.TFrame', padding=10)
        action_frame.pack(side="right", fill="y")
        
        # Compteurs
        self.count_label = ttk.Label(action_frame, text="Sélection: 0 éléments", 
                                   style='Header.TLabel')
        self.count_label.pack(pady=(0, 10))
        
        # Bouton principal
        self.start_button = ttk.Button(action_frame, text="🚀 LANCER LA TRADUCTION", 
                                     command=self.start_translation, 
                                     style='Success.TButton', width=20)
        self.start_button.pack(pady=(0, 5), fill="x")
        
        # Boutons secondaires
        button_row = ttk.Frame(action_frame, style='Dark.TFrame')
        button_row.pack(fill="x", pady=(5, 0))
        
        self.stop_button = ttk.Button(button_row, text="⏹️ Arrêter", 
                                    command=self.stop_translation,
                                    style='Danger.TButton', state="disabled")
        self.stop_button.pack(fill="x")
        
    def create_progress_section(self, parent):
        """Crée la section de progression."""
        progress_frame = ttk.LabelFrame(parent, text="📊 Progression", 
                                      style='Dark.TFrame', padding=10)
        progress_frame.pack(fill="x")
        
        # Status
        status_frame = ttk.Frame(progress_frame, style='Dark.TFrame')
        status_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(status_frame, text="Status:", style='Header.TLabel').pack(side="left")
        self.status_label = ttk.Label(status_frame, textvariable=self.status_var, 
                                    style='Dark.TLabel')
        self.status_label.pack(side="left", padx=(10, 0))
        
        # Progress bar
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, 
                                          maximum=100, length=400, mode='determinate')
        self.progress_bar.pack(fill="x")
        
    def setup_pipeline(self):
        """Initialise le pipeline."""
        try:
            self.config = ApplicationConfig.from_env()
            self.pipeline = None
            self.refresh_tree_data()
            # Scanner automatiquement la structure CBZ au démarrage
            self.scan_cbz_structure()
            # Charger les modèles Ollama disponibles
            self.refresh_models()
            self.refresh_ocr_filter_models()
            
            # Hide OCR model selector initially (since OCR filter is disabled by default)
            self.ocr_model_frame.pack_forget()
            self.log("Interface hiérarchique initialisée ✨")
        except Exception as e:
            self.log(f"Erreur: {e}")
            
    def log(self, message: str):
        """Log avec gestion d'encodage."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        try:
            print(f"[{timestamp}] {message}")
        except UnicodeEncodeError:
            clean_message = message.encode('ascii', 'ignore').decode('ascii')
            print(f"[{timestamp}] {clean_message}")
        
        display_msg = message[:60] + "..." if len(message) > 60 else message
        self.status_var.set(display_msg)
        
    def browse_input_dir(self):
        """Sélectionne le dossier d'entrée."""
        directory = filedialog.askdirectory(
            title="Sélectionner le dossier source",
            initialdir=self.input_dir.get()
        )
        if directory:
            self.input_dir.set(directory)
            self.refresh_tree_data()
            
    def browse_output_dir(self):
        """Sélectionne le dossier de sortie."""
        directory = filedialog.askdirectory(
            title="Sélectionner le dossier de sortie", 
            initialdir=self.output_dir.get()
        )
        if directory:
            self.output_dir.set(directory)
            
    def refresh_models(self):
        """Actualise la liste des modèles Ollama disponibles."""
        try:
            self.log("🔄 Recherche des modèles Ollama...")
            from src.core.translation_service import OllamaTranslationService
            
            models = OllamaTranslationService.get_model_names()
            
            if models and len(models) > 0:
                self.model_combo['values'] = models
                current_model = self.selected_model.get()
                if current_model not in models:
                    self.selected_model.set(models[0])
                self.log(f"✅ {len(models)} modèles disponibles: {', '.join(models[:3])}" + 
                        (f"..." if len(models) > 3 else ""))
            else:
                self.model_combo['values'] = ["gemma3:12b"]
                self.selected_model.set("gemma3:12b")
                self.log("⚠️ Aucun modèle - utilisez 'ollama pull gemma3:12b'")
                
        except Exception as e:
            self.log(f"❌ Erreur récupération modèles: {e}")
            self.model_combo['values'] = ["gemma3:12b"]
            self.selected_model.set("gemma3:12b")
    
    def clear_translation_cache(self):
        """Vide le cache de traduction."""
        try:
            from src.core.translation_service import OllamaTranslationService
            from tkinter import messagebox
            
            # Créer un service temporaire pour accéder au cache
            temp_service = OllamaTranslationService(self.config.translation)
            temp_service.clear_all_cache()
            self.log("🗑️ Cache de traduction vidé")
            messagebox.showinfo("Cache vidé", "Le cache de traduction a été vidé avec succès.")
            
        except Exception as e:
            self.log(f"❌ Erreur lors du vidage du cache: {e}")
            messagebox.showerror("Erreur", f"Erreur lors du vidage du cache: {e}")
    
    def refresh_ocr_filter_models(self):
        """Actualise la liste des modèles Ollama disponibles pour le filtrage OCR."""
        try:
            self.log("🔄 Recherche des modèles Ollama pour filtrage OCR...")
            from src.core.translation_service import OllamaTranslationService
            
            models = OllamaTranslationService.get_model_names()
            
            if models and len(models) > 0:
                self.ocr_filter_model_combo['values'] = models
                current_model = self.selected_ocr_filter_model.get()
                if current_model not in models:
                    self.selected_ocr_filter_model.set(models[0])
                self.log(f"Modèles OCR disponibles: {', '.join(models[:3])}" + 
                        (f"..." if len(models) > 3 else ""))
            else:
                self.ocr_filter_model_combo['values'] = ["gemma3:12b"]
                self.selected_ocr_filter_model.set("gemma3:12b")
                self.log("Aucun modèle OCR - utilisez 'ollama pull <model>'")
                
        except Exception as e:
            self.log(f"Erreur récupération modèles OCR: {e}")
            self.ocr_filter_model_combo['values'] = ["gemma3:12b"]
            self.selected_ocr_filter_model.set("gemma3:12b")
    
    def on_ocr_filter_toggled(self):
        """Gère l'activation/désactivation du filtre OCR."""
        enabled = self.enable_ocr_filter.get()
        
        # Show/hide OCR model selection based on filter enabled state
        if enabled:
            # Pack le sélecteur OCR filter AVANT la section des langues
            self.ocr_model_frame.pack(fill="x", pady=(5, 0), before=self.language_frame)
            # Refresh models if first time enabling
            if not self.ocr_filter_model_combo['values']:
                self.refresh_ocr_filter_models()
        else:
            self.ocr_model_frame.pack_forget()
        
        # Refresh preview
        self.refresh_preview()
        
        self.log(f"Filtrage OCR: {'Activé' if enabled else 'Désactivé'}")
    
    def on_ocr_filter_model_changed(self, event=None):
        """Gère le changement de modèle OCR filter."""
        new_model = self.selected_ocr_filter_model.get()
        self.log(f"🔄 Modèle OCR filter changé: {new_model}")
        
        # Update preview
        self.refresh_preview()
        
        # Optionnel: Alerter sur l'impact du cache
        from tkinter import messagebox
        if hasattr(self, '_last_ocr_filter_model') and self._last_ocr_filter_model != new_model:
            result = messagebox.askyesno(
                "Changement de modèle OCR",
                f"Modèle OCR filter changé: {new_model}\n\n"
                "Cela peut affecter la qualité du filtrage des artéfacts OCR.\n"
                "Continuer ?"
            )
            if not result:
                # Revert to previous model
                self.selected_ocr_filter_model.set(self._last_ocr_filter_model)
                return
        
        self._last_ocr_filter_model = new_model
    
    def on_model_changed(self, event=None):
        """Gère le changement de modèle."""
        new_model = self.selected_model.get()
        self.log(f"🔄 Modèle changé: {new_model}")
        
        # Optionnel: Alerter sur l'impact du cache
        from tkinter import messagebox
        if hasattr(self, '_last_model') and self._last_model != new_model:
            result = messagebox.askyesno(
                "Changement de modèle",
                f"Modèle changé: {new_model}\n\n"
                "Le cache contient des traductions de l'ancien modèle.\n"
                "Voulez-vous vider le cache pour éviter les conflits ?"
            )
            if result:
                self.clear_translation_cache()
        
        self._last_model = new_model
    
    def _get_language_code_from_display(self, display_value):
        """Convertit l'affichage de langue vers le code de langue."""
        if not display_value or not hasattr(self, 'supported_languages'):
            return None
            
        for code, display in self.supported_languages.items():
            if display == display_value:
                return code
        return None
    
    def on_source_language_changed(self, event=None):
        """Gère le changement de langue source et met à jour automatiquement le modèle OCR."""
        display_value = self.source_language_combo.get()
        language_code = self._get_language_code_from_display(display_value)
        
        if language_code:
            # Mettre à jour la langue source
            self.source_language.set(language_code)
            
            # Mapper automatiquement vers le modèle OCR approprié
            ocr_model = self.language_to_ocr_model.get(language_code, "fr")
            self.selected_ocr_model.set(ocr_model)
            
            self.log(f"🌍 Langue source changée: {display_value} (code: {language_code})")
            self.log(f"🔍 Modèle OCR automatiquement sélectionné: {ocr_model}")
            self.refresh_preview()
        else:
            self.log(f"⚠️ Code langue non trouvé pour: {display_value}")
    
    def on_target_language_changed(self, event=None):
        """Gère le changement de langue cible."""
        display_value = self.target_language_combo.get()
        language_code = self._get_language_code_from_display(display_value)
        
        if language_code:
            self.target_language.set(language_code)
            self.log(f"🌍 Langue cible changée: {display_value} (code: {language_code})")
            self.refresh_preview()
        else:
            self.log(f"⚠️ Code langue non trouvé pour: {display_value}")
    
    # Note: OCR model selection is now handled automatically through language selection
    # The old _get_ocr_model_code_from_display and on_ocr_model_changed methods have been removed
    # as OCR models are now automatically mapped from the selected source language
    
    def detect_context_for_selection(self):
        """Détecte le contexte pour les mangas sélectionnés."""
        try:
            from src.core.context_service import MangaContextService
            
            selected = self.get_selected_items()
            
            # Récupérer tous les mangas sélectionnés (complets ou chapitres)
            manga_names = set()
            
            # Mangas complets
            for manga_name in selected["manga"]:
                manga_names.add(manga_name)
            
            # Mangas des chapitres sélectionnés
            for manga_name, chapter_name in selected["chapters"]:
                manga_names.add(manga_name)
            
            # Mangas des images sélectionnées
            for parent_info, image_name in selected["images"]:
                parts = parent_info.split("/")
                if len(parts) >= 1:
                    manga_names.add(parts[0])
            
            if not manga_names:
                self.current_context = ""
                return
            
            # Pour l'instant, utiliser le contexte du premier manga sélectionné
            # (dans le futur, on pourrait combiner plusieurs contextes)
            context_service = MangaContextService()
            
            for manga_name in manga_names:
                manga_dir = Path(self.input_dir.get()) / manga_name
                context = context_service.get_manga_context(manga_dir)
                
                if context:
                    self.current_context = context
                    self.log(f"📖 Contexte détecté pour {manga_name}: {len(context)} chars")
                    return
            
            self.current_context = ""
            self.log("📖 Aucun contexte trouvé pour les mangas sélectionnés")
            
        except Exception as e:
            self.log(f"❌ Erreur détection contexte: {e}")
            self.current_context = ""
    
# Méthode d'installation supprimée - utiliser 'ollama pull model_name' manuellement
            
    def refresh_tree_data(self):
        """Actualise l'arbre hiérarchique avec les données."""
        try:
            # Nettoyer l'arbre
            for item in self.tree.get_children():
                self.tree.delete(item)
            
            self.tree_data = {}
            
            input_path = Path(self.input_dir.get())
            if not input_path.exists():
                self.log("Dossier source introuvable")
                return
                
            manga_dirs = [d for d in input_path.iterdir() if d.is_dir()]
            if not manga_dirs:
                self.log("Aucun manga trouvé")
                return
            
            # Construire l'arbre hiérarchique
            for manga_dir in sorted(manga_dirs, key=lambda x: self.natural_sort_key(x.name)):
                manga_name = manga_dir.name
                self.tree_data[manga_name] = {}
                
                # Compter chapitres et pages totales
                chapter_count = 0
                total_pages = 0
                
                chapters = [d for d in manga_dir.iterdir() if d.is_dir()]
                for chapter_dir in sorted(chapters, key=lambda x: self.natural_sort_key(x.name)):
                    chapter_name = chapter_dir.name
                    chapter_count += 1
                    
                    # Compter images dans le chapitre
                    image_files = get_image_files_from_directory(chapter_dir)
                    page_count = len(image_files)
                    total_pages += page_count
                    
                    self.tree_data[manga_name][chapter_name] = image_files
                
                # Ajouter le manga à l'arbre
                manga_item = self.tree.insert("", "end", text=f"📚 {manga_name}", 
                                            values=("Manga", f"{chapter_count} ch", "Non sélectionné"),
                                            tags=("manga",))
                
                # Ajouter les chapitres
                for chapter_name, image_files in sorted(self.tree_data[manga_name].items(), key=lambda x: self.natural_sort_key(x[0])):
                    chapter_item = self.tree.insert(manga_item, "end", text=f"📖 {chapter_name}", 
                                                  values=("Chapitre", f"{len(image_files)} p", "Non sélectionné"),
                                                  tags=("chapter",))
                    
                    # Ajouter les images
                    for image_file in sorted(image_files, key=lambda x: self.natural_sort_key(x.name)):
                        self.tree.insert(chapter_item, "end", text=f"🖼️ {image_file.name}", 
                                       values=("Image", "1", "Non sélectionné"),
                                       tags=("image",))
            
            self.log(f"Arbre chargé: {len(manga_dirs)} manga")
            self.refresh_preview()
            
        except Exception as e:
            self.log(f"Erreur chargement: {e}")
            
    def on_tree_click(self, event):
        """Gérer les clics sur l'arbre."""
        item = self.tree.identify('item', event.x, event.y)
        if not item:
            return
            
        # Toggle sélection avec cascade
        self.toggle_selection_cascade(item)
        
    def on_tree_double_click(self, event):
        """Gérer les double-clics (déployer/replier)."""
        item = self.tree.identify('item', event.x, event.y)
        if not item:
            return
            
        # Toggle open/close
        if self.tree.item(item, "open"):
            self.tree.item(item, open=False)
        else:
            self.tree.item(item, open=True)
            
    def toggle_selection_cascade(self, item):
        """Toggle la sélection avec effet cascade."""
        current_tags = self.tree.item(item, "tags")
        
        if "selected" in current_tags:
            # Désélectionner en cascade
            self.deselect_cascade(item)
        else:
            # Sélectionner en cascade
            self.select_cascade(item)
            
        self.detect_context_for_selection()
        self.refresh_preview()
        
    def select_cascade(self, item):
        """Sélectionne un élément et tous ses enfants (cascade)."""
        # Sélectionner l'item
        current_tags = list(self.tree.item(item, "tags"))
        if "selected" not in current_tags:
            current_tags.append("selected")
            self.tree.item(item, tags=current_tags)
            self.tree.set(item, "status", "✓ Sélectionné")
        
        # Sélectionner récursivement tous les enfants
        for child in self.tree.get_children(item):
            self.select_cascade(child)
            
    def deselect_cascade(self, item):
        """Désélectionne un élément et tous ses enfants (cascade)."""
        # Désélectionner l'item
        current_tags = list(self.tree.item(item, "tags"))
        if "selected" in current_tags:
            current_tags.remove("selected")
            self.tree.item(item, tags=current_tags)
            self.tree.set(item, "status", "Non sélectionné")
        
        # Désélectionner récursivement tous les enfants
        for child in self.tree.get_children(item):
            self.deselect_cascade(child)
            
    def select_all_cascade(self):
        """Sélectionne tout l'arbre."""
        for item in self.tree.get_children(""):
            self.select_cascade(item)
        self.detect_context_for_selection()
        self.refresh_preview()
        self.log("Tout sélectionné en cascade ✓")
        
    def deselect_all_cascade(self):
        """Désélectionne tout l'arbre."""
        for item in self.tree.get_children(""):
            self.deselect_cascade(item)
        self.detect_context_for_selection()
        self.refresh_preview()
        self.log("Tout désélectionné ✗")
        
    def get_selected_items(self):
        """Récupère tous les éléments sélectionnés."""
        selected = {"manga": [], "chapters": [], "images": []}
        
        def collect_selected(item, parent_info=None):
            current_tags = self.tree.item(item, "tags")
            item_text = self.tree.item(item, "text")
            
            if "selected" in current_tags:
                if "manga" in current_tags:
                    manga_name = item_text.replace("📚 ", "")
                    selected["manga"].append(manga_name)
                elif "chapter" in current_tags and parent_info:
                    chapter_name = item_text.replace("📖 ", "")
                    selected["chapters"].append((parent_info, chapter_name))
                elif "image" in current_tags and parent_info:
                    image_name = item_text.replace("🖼️ ", "")
                    selected["images"].append((parent_info, image_name))
            
            # Récursion sur les enfants
            for child in self.tree.get_children(item):
                if "manga" in current_tags:
                    child_parent_info = item_text.replace("📚 ", "")
                elif "chapter" in current_tags:
                    child_parent_info = parent_info + "/" + item_text.replace("📖 ", "")
                else:
                    child_parent_info = parent_info
                    
                collect_selected(child, child_parent_info)
                
        for root_item in self.tree.get_children(""):
            collect_selected(root_item)
            
        return selected
        
    def refresh_preview(self):
        """Met à jour l'aperçu de la sélection hiérarchique."""
        selected = self.get_selected_items()
        
        manga_count = len(selected["manga"])
        chapter_count = len(selected["chapters"]) 
        image_count = len(selected["images"])
        
        preview = f"SÉLECTION HIÉRARCHIQUE CASCADE\n"
        preview += f"Source: {self.input_dir.get()}\n"
        preview += f"Sortie: {self.output_dir.get()}\n"
        preview += f"Modèle: {self.selected_model.get()}\n"
        preview += f"Filtrage OCR: {'[ACTIVE]' if self.enable_ocr_filter.get() else '[DESACTIVE]'}\n"
        if self.enable_ocr_filter.get():
            preview += f"Modèle OCR Filter: {self.selected_ocr_filter_model.get()}\n"
        
        # Afficher les langues sélectionnées 
        source_display = self.source_language_combo.get() if hasattr(self, 'source_language_combo') else "🌐 Détection automatique"
# Afficher les langues sélectionnées 
        source_display = self.source_language_combo.get() if hasattr(self, 'source_language_combo') else "🇫🇷 Français"
        target_display = self.target_language_combo.get() if hasattr(self, 'target_language_combo') else "🇫🇷 Français"
        
        # Afficher le modèle OCR sélectionné automatiquement
        source_code = self._get_language_code_from_display(source_display)
        ocr_model = self.language_to_ocr_model.get(source_code, 'fr') if source_code else 'fr'
        ocr_display_name = {'fr': 'Latin', 'en': 'Anglais', 'ch': 'Chinois', 'japan': 'Japonais', 'korean': 'Coréen'}.get(ocr_model, ocr_model.upper())
        
        preview += f"Traduction: {source_display} → {target_display}\n"
        preview += f"Modèle OCR: {ocr_display_name} (automatique)\n"
        
        context_status = "[DETECTE]" if self.current_context else "[NON TROUVE]"
        preview += f"Contexte manga: {context_status}\n\n"
        preview += f"Sélection:\n"
        preview += f"• {manga_count} manga(s) complets\n"
        preview += f"• {chapter_count} chapitre(s) individuels\n" 
        preview += f"• {image_count} image(s) individuelles\n\n"
        
        if manga_count > 0:
            preview += f"Manga: {', '.join(selected['manga'][:3])}"
            if manga_count > 3:
                preview += f" (+{manga_count-3})"
            preview += "\n"
        
        # Afficher un aperçu du contexte s'il existe
        if self.current_context:
            context_preview = self.current_context[:100].replace('\n', ' ')
            if len(self.current_context) > 100:
                context_preview += "..."
            preview += f"\n📖 Contexte: {context_preview}\n"
                
        count_text = f"Sélection: {manga_count}M + {chapter_count}C + {image_count}I"
        
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", preview)
        self.count_label.configure(text=count_text)
        
        
    def start_translation(self):
        """Démarre la traduction avec sélection hiérarchique."""
        if self.processing:
            return
            
        # Validation de la sélection
        selected = self.get_selected_items()
        total_selected = len(selected["manga"]) + len(selected["chapters"]) + len(selected["images"])
        if total_selected == 0:
            messagebox.showerror("Erreur", "Aucun élément sélectionné dans l'arbre hiérarchique")
            return
                
        # Démarrer traitement
        self.processing = True
        self._update_ui_state(processing=True)
        
        thread = threading.Thread(target=self._process_translation, daemon=True)
        thread.start()
        
    def _update_ui_state(self, processing: bool):
        """Met à jour l'état de l'interface."""
        if processing:
            self.start_button.configure(state="disabled", text="🔄 TRAITEMENT...")
            self.stop_button.configure(state="normal")
        else:
            self.start_button.configure(state="normal", text="🚀 LANCER LA TRADUCTION")
            self.stop_button.configure(state="disabled")
            
    def _process_translation(self):
        """Traite la traduction avec sélection hiérarchique."""
        try:
            self.log("Initialisation du pipeline...")
            
            # Mettre à jour les chemins dans la config avec les valeurs de l'interface
            input_path = Path(self.input_dir.get())
            output_path = Path(self.output_dir.get())
            
            self.config.paths.base_input_dir = input_path
            self.config.paths.base_output_dir = output_path  # LE BON CHAMP !
            
            # Mettre à jour le modèle de traduction sélectionné
            self.config.translation.model = self.selected_model.get()
            self.log(f"Utilisation du modèle: {self.config.translation.model}")
            
            # Mettre à jour le modèle OCR filter si activé
            if self.enable_ocr_filter.get():
                self.config.ocr_filter.model = self.selected_ocr_filter_model.get()
                self.log(f"Utilisation du modèle OCR filter: {self.config.ocr_filter.model}")
            else:
                self.log("Filtrage OCR désactivé")
            
            # Mettre à jour les langues de traduction
            # CORRECTION: Utiliser directement les valeurs des combos (qui sont les vraies valeurs affichées)
            # au lieu de self.source_language et self.target_language qui peuvent être désynchronisées
            source_display = self.source_language_combo.get() if hasattr(self, 'source_language_combo') else "🌐 Détection automatique"
            target_display = self.target_language_combo.get() if hasattr(self, 'target_language_combo') else "🇫🇷 Français"
            
            self.log(f"DEBUG - Affichage combo source: '{source_display}'")
            self.log(f"DEBUG - Affichage combo target: '{target_display}'")
            
            # Convertir les affichages vers les codes de langue
            source_code = self._get_language_code_from_display(source_display)
            target_code = self._get_language_code_from_display(target_display)
            
            self.log(f"DEBUG - Codes convertis: source='{source_code}', target='{target_code}'")
            
            if source_code:
                self.config.translation.source_language = source_code
            if target_code:
                self.config.translation.target_language = target_code
            
            # Utiliser le modèle OCR automatiquement mappé depuis la langue source
            ocr_model = self.selected_ocr_model.get() if hasattr(self, 'selected_ocr_model') else "fr"
            
            self.log(f"DEBUG - Modèle OCR automatiquement mappé: '{ocr_model}'")
            
            if ocr_model:
                self.config.ocr.language = ocr_model
                self.log(f"🔍 Modèle OCR configuré: {ocr_model}")
            else:
                self.log(f"⚠️ Modèle OCR non trouvé, utilisation du défaut: fr")
                self.config.ocr.language = "fr"
                
            self.log(f"Configuration finale - Langues: {source_code} → {target_code}, OCR: {self.config.ocr.language}")
            self.log(f"Sélection unifiée activée - Une seule sélection contrôle langue source + modèle OCR")
            
            # Les autres chemins sont gérés automatiquement par le pipeline
            # basé sur base_output_dir (pas besoin de les définir explicitement)
            
            # IMPORTANT: Créer le pipeline APRÈS avoir mis à jour la configuration
            # pour s'assurer que les services utilisent les bonnes langues
            self.pipeline = MangaTranslationPipeline(
                self.config, 
                enable_ocr_filter=self.enable_ocr_filter.get()
            )
            
            # Vérification supplémentaire: afficher la config utilisée par le pipeline
            self.log(f"CONFIG PIPELINE - Source: {self.pipeline.config.translation.source_language}, Target: {self.pipeline.config.translation.target_language}")
            
            # Reset stop flag for new processing
            self.pipeline.reset_stop_flag()
            
            # Traitement de la sélection hiérarchique uniquement
            self._process_hierarchical_selection()
                
            self.log("Traduction terminée avec succès! ✨")
            
        except Exception as e:
            self.log(f"Erreur: {e}")
            
        finally:
            self.processing = False
            # Reset pipeline stop flag for future use
            if hasattr(self, 'pipeline') and self.pipeline:
                self.pipeline.reset_stop_flag()
            self.root.after(0, lambda: self._update_ui_state(processing=False))
            self.root.after(0, lambda: self.progress_var.set(0))
            
            
    def _process_hierarchical_selection(self):
        """Traite la sélection hiérarchique."""
        selected = self.get_selected_items()
        
        # Calculer le total d'éléments à traiter
        total_manga = len(selected["manga"])
        total_chapters = len(selected["chapters"])
        total_images = len(selected["images"])
        total_items = total_manga + total_chapters + total_images
        
        if total_items == 0:
            self.log("Aucun élément sélectionné à traiter")
            return
            
        self.log(f"Traitement de {total_manga}M + {total_chapters}C + {total_images}I éléments...")
        processed_items = 0
        
        # Initialiser la progress bar
        self.root.after(0, lambda: self.progress_var.set(0))
        
        # Traiter les manga complets
        for i, manga_name in enumerate(selected["manga"]):
            if not self.processing:
                return
                
            self.root.after(0, lambda m=manga_name: self.log(f"Traitement manga: {m}"))
            
            # Mettre à jour la progress bar au début du manga
            progress = (processed_items / total_items) * 100
            self.root.after(0, lambda p=progress: self.progress_var.set(p))
            
            try:
                # Double check for stop request before processing
                if not self.processing:
                    return
                    
                results = self.pipeline.process_manga_series(manga_name)
                success_count = sum(sum(1 for page in chapter.pages if page.success) for chapter in results)
                total_count = sum(len(chapter.pages) for chapter in results)
                
                self.root.after(0, lambda m=manga_name, s=success_count, t=total_count: 
                              self.log(f"Manga {m}: {s}/{t} pages ✓"))
                
                processed_items += 1
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                
            except Exception as e:
                processed_items += 1  # Compter même en cas d'erreur
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                self.root.after(0, lambda m=manga_name, e=str(e): self.log(f"Erreur manga {m}: {e}"))
        
        # Traiter les chapitres individuels
        for manga_name, chapter_name in selected["chapters"]:
            if not self.processing:
                return
                
            self.root.after(0, lambda m=manga_name, c=chapter_name: 
                          self.log(f"Traitement chapitre: {m}/{c}"))
            
            # Mettre à jour la progress bar au début du chapitre
            progress = (processed_items / total_items) * 100
            self.root.after(0, lambda p=progress: self.progress_var.set(p))
            
            try:
                # Double check for stop request before processing
                if not self.processing:
                    return
                    
                chapter_path = Path(self.input_dir.get()) / manga_name / chapter_name
                if chapter_path.exists():
                    image_files = get_image_files_from_directory(chapter_path)
                    
                    if image_files:
                        result = self.pipeline.process_chapter(chapter_path, image_files)
                        success_count = sum(1 for page in result.pages if page.success)
                        
                        self.root.after(0, lambda c=chapter_name, s=success_count, t=len(image_files): 
                                      self.log(f"Chapitre {c}: {s}/{t} pages ✓"))
                        
                processed_items += 1
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                        
            except Exception as e:
                processed_items += 1  # Compter même en cas d'erreur
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                self.root.after(0, lambda c=chapter_name, e=str(e): self.log(f"Erreur chapitre {c}: {e}"))
                
        # Traiter les images individuelles (une par une comme chapitre)
        for parent_info, image_name in selected["images"]:
            if not self.processing:
                return
                
            self.root.after(0, lambda i=image_name: self.log(f"Traitement image: {i}"))
            
            # Mettre à jour la progress bar au début de l'image
            progress = (processed_items / total_items) * 100
            self.root.after(0, lambda p=progress: self.progress_var.set(p))
            
            try:
                # Double check for stop request before processing
                if not self.processing:
                    return
                    
                # Trouver le chemin complet de l'image
                parts = parent_info.split("/")
                if len(parts) >= 2:
                    manga_name, chapter_name = parts[0], parts[1]
                    chapter_path = Path(self.input_dir.get()) / manga_name / chapter_name
                    image_path = chapter_path / image_name
                    
                    if image_path.exists():
                        # Traiter comme un chapitre avec une seule image
                        result = self.pipeline.process_chapter(chapter_path, [image_path])
                        if result and len(result.pages) > 0 and result.pages[0].success:
                            self.root.after(0, lambda i=image_name: self.log(f"Image {i}: ✓"))
                        else:
                            self.root.after(0, lambda i=image_name: self.log(f"Image {i}: Erreur"))
                        
                processed_items += 1
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                        
            except Exception as e:
                processed_items += 1  # Compter même en cas d'erreur
                progress = (processed_items / total_items) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                self.root.after(0, lambda i=image_name, e=str(e): self.log(f"Erreur image {i}: {e}"))
        
        # Terminer avec succès
        self.root.after(0, lambda: self.progress_var.set(100))
        self.log(f"✨ Traitement terminé: {total_manga}M + {total_chapters}C + {total_images}I")
            
    def stop_translation(self):
        """Arrête la traduction."""
        self.processing = False
        
        # Also request stop from pipeline if it exists
        if hasattr(self, 'pipeline') and self.pipeline:
            self.pipeline.request_stop()
            
        self.log("Arrêt demandé... ⏹️")
        
    def run(self):
        """Lance l'application."""
        def on_closing():
            if self.processing:
                if messagebox.askokcancel("Quitter", "Traduction en cours. Quitter?"):
                    self.processing = False
                    # Also request stop from pipeline if it exists
                    if hasattr(self, 'pipeline') and self.pipeline:
                        self.pipeline.request_stop()
                    self.root.destroy()
            else:
                self.root.destroy()
                
        self.root.protocol("WM_DELETE_WINDOW", on_closing)
        self.root.mainloop()

def main():
    """Point d'entrée."""
    app = HierarchicalMangaTranslator()
    app.run()

if __name__ == "__main__":
    main()