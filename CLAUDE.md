# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TraductionBD is a manga/comic translation pipeline that processes manga scans through OCR, translation, and text overlay to produce translated CBZ files. The workflow processes images from Korean/Chinese/Japanese to French using PaddleOCR and Ollama LLM.

## Setup Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the main translation pipeline
python src/main.py
```

## Architecture

The project follows a modular pipeline architecture with these core components:

### Main Pipeline (`src/main.py`)
- Entry point that orchestrates the full translation workflow
- Processes images from `inputs/scans/` in natural order
- Outputs to `outputs/translated_chapter/` and `outputs/cbz_output/`
- Launches Ollama executable automatically (`launch_exe()`)

### Core Modules
- **`ocr.py`**: PaddleOCR integration for text detection and extraction
- **`traduction.py`**: Ollama LLM integration for translation (Korean/Chinese/Japanese → French)  
- **`img_tools.py`**: Image manipulation (cropping, text removal, text overlay)
- **`cbz_export.py`**: CBZ file generation for comic readers
- **`tools.py`**: Utilities (folder cleaning, process management, natural sorting)

### Data Flow
1. **OCR**: Extract text polygons from manga pages using PaddleOCR
2. **Clustering**: Group nearby text regions using spatial clustering
3. **Translation**: Send extracted text to Ollama (gemma3:12b model) for French translation
4. **Text Removal**: Create solid color patches to replace original text
5. **Text Overlay**: Draw French translations using Komika font
6. **CBZ Export**: Package translated pages into CBZ format

### Key Directory Structure
```
inputs/
  scans/[manga-name]/[chapter]/page_*.*    # Input manga scans (jpg, png, webp, bmp, tiff)
  fonts/Komika Text-FontZillion/           # Font for text overlay
outputs/
  ocr_outputs/          # Text region crops
  text_remove_outputs/  # Solid color patches
  translated_chapter/   # Final translated pages
  cbz_output/          # CBZ files for comic readers
src/                   # Source code modules
notebooks/            # Jupyter experiments (main.ipynb)
```

## Translation Configuration

The translation system uses:
- **OCR Model**: PaddleOCR with French language model (better for English detection)
- **Translation Model**: Ollama gemma3:12b for Korean/Chinese/Japanese → French
- **Font**: Komika Text (bold) for comic-style text overlay
- **Output Format**: Uppercase French text with comic formatting

## Development Notes

- The pipeline processes entire directory trees recursively with natural sorting
- OCR attempts up to 3 retries per image with score filtering (min_score=0.7)
- Text clustering uses margin_factor=0.2 for grouping nearby text regions
- Translation prompts are specifically tuned for webtoon/manga dialogue
- CBZ files are generated after each chapter is completely processed