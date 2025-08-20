#!/usr/bin/env python3
"""Script pour réorganiser les sections dans gui_hierarchique.py"""

# Lire le fichier
with open('gui_hierarchique.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Trouver les positions des sections
lines = content.splitlines()

# Localiser les indices des sections importantes
model_buttons_end = -1
ocr_filter_start = -1
ocr_filter_end = -1
language_start = -1

for i, line in enumerate(lines):
    if 'refresh_models' in line:
        # Trouver la fin de cette ligne (peut s'étendre sur plusieurs lignes)
        j = i
        while j < len(lines) and not lines[j].strip().endswith(')'):
            j += 1
        model_buttons_end = j
    elif '# OCR Filter option' in line:
        ocr_filter_start = i
    elif '# Language selection' in line:
        if ocr_filter_start != -1 and ocr_filter_end == -1:
            ocr_filter_end = i - 1  # La ligne avant "# Language selection"
        language_start = i

print(f"Model buttons end: line {model_buttons_end + 1}")
print(f"OCR Filter start: line {ocr_filter_start + 1}")
print(f"OCR Filter end: line {ocr_filter_end + 1}")
print(f"Language start: line {language_start + 1}")

if all(x != -1 for x in [model_buttons_end, ocr_filter_start, ocr_filter_end, language_start]):
    # Extraire les sections
    before_ocr = lines[:model_buttons_end + 1]
    ocr_section = lines[ocr_filter_start:ocr_filter_end + 1]
    between_sections = lines[ocr_filter_end + 1:language_start]  # Lignes vides entre les sections
    language_and_after = lines[language_start:]
    
    # Réorganiser : avant_ocr + section_ocr + section_langue
    new_lines = before_ocr + [''] + ocr_section + [''] + language_and_after
    
    # Écrire le nouveau fichier
    with open('gui_hierarchique.py', 'w', encoding='utf-8') as f:
        f.write('\n'.join(new_lines))
    
    print("Reorganisation terminee!")
    print("Ordre maintenant: Modele de traduction -> Filtrage OCR -> Modele OCR Filter -> Langues de traduction")
else:
    print("Impossible de localiser toutes les sections")