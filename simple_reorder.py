#!/usr/bin/env python3
"""Script simple pour réorganiser les sections"""

# Lire le fichier
with open('gui_hierarchique.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Remplacer dans l'ordre souhaité par l'utilisateur
# Déplacer toute la section OCR Filter avant la section Language selection

# D'abord extraire la section OCR Filter (lignes 582-620 environ)
lines = content.splitlines()

# Trouver les sections
ocr_filter_start = None
ocr_model_end = None
language_start = None

for i, line in enumerate(lines):
    if line.strip() == "# OCR Filter option":
        ocr_filter_start = i
    elif line.strip().startswith("ttk.Button(self.ocr_model_frame") and "refresh_ocr_filter_models" in line:
        # Trouver la fin de ce bouton (ligne suivante avec .pack)
        j = i + 1
        while j < len(lines) and ".pack(" not in lines[j]:
            j += 1
        ocr_model_end = j
    elif line.strip() == "# Language selection" and ocr_filter_start is not None:
        language_start = i
        break

if all(x is not None for x in [ocr_filter_start, ocr_model_end, language_start]):
    print(f"OCR Filter: lignes {ocr_filter_start+1}-{ocr_model_end+1}")
    print(f"Language selection: ligne {language_start+1}")
    
    # Extraire les parties
    before_ocr = lines[:ocr_filter_start]
    ocr_section = lines[ocr_filter_start:ocr_model_end+1]
    between_empty = []  # lignes vides entre les sections
    language_and_after = lines[language_start:]
    
    # Ignorer les lignes vides entre ocr_model_end et language_start
    for i in range(ocr_model_end+1, language_start):
        if lines[i].strip() == "":
            between_empty.append(lines[i])
    
    # Reconstruire : avant_ocr + ocr_section + lignes_vides + language_and_after
    new_lines = before_ocr + ocr_section + between_empty + language_and_after
    
    # Écrire
    with open('gui_hierarchique.py', 'w', encoding='utf-8') as f:
        f.write('\n'.join(new_lines))
    
    print("Reordre termine - OCR Filter maintenant avant Language selection")
else:
    print(f"Sections non trouvees: ocr_start={ocr_filter_start}, ocr_end={ocr_model_end}, lang={language_start}")