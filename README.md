# Electoral Roll Extractor

> Extract, process, and structure voter information from electoral roll PDFs with high accuracy.

This tool automatically extracts voter information from scanned electoral roll PDFs and converts it into structured data formats (CSV/Excel) for easy analysis and use.

## System Workflow and Technology Stack

```mermaid
flowchart TD
    classDef mainNode fill:#f5b041,stroke:#333,stroke-width:2px,color:#333,font-weight:bold,rounded:10px
    classDef processNode fill:white,stroke:#333,stroke-width:1px,color:#333,font-weight:bold,rounded:8px
    classDef techNode fill:#f8f9fa,stroke:#ddd,stroke-width:1px,color:#555,font-weight:bold,font-style:italic,rounded:8px
    classDef subgraphStyle fill:transparent,stroke:#aaa,stroke-width:1px,color:#555,font-weight:bold,rounded:15px
    
    A([Electoral Roll raw PDF]) ==> B
    
    subgraph B["🔍 Image Processing"]
      direction LR
      B1["PDF to Images<br>Grayscale Conversion<br>Noise Reduction<br>Binary Thresholding"]
      B2["Technologies:<br>PDF2Image, Poppler<br>OpenCV, Pillow"]
      B1 -.- B2
    end
    
    B ==> C
    
    subgraph C["📦 Box Detection"]
      direction LR
      C1["Contour Detection<br>Region Extraction<br>Watermark Removal"]
      C2["Technologies:<br>OpenCV, NumPy"]
      C1 -.- C2
    end
    
    C ==> D
    
    subgraph D["📝 Text Extraction"]
      direction LR
      D1["Region Identification<br>OCR Processing<br>Text Collection"]
      D2["Technologies:<br>Tesseract"]
      D1 -.- D2
    end
    
    D ==> E
    
    subgraph E["🔄 Data Processing"]
      direction LR
      E1["Text Cleaning<br>Field Extraction<br>Data Structuring"]
      E2["Technologies:<br>Pandas, RegEx"]
      E1 -.- E2
    end
    
    E ==> F([Structured CSV Output])
    
    %% Apply custom styles
    class A,F mainNode
    class B1,C1,D1,E1 processNode
    class B2,C2,D2,E2 techNode
    class B,C,D,E subgraphStyle
    
    %% Color the main process boxes
    style B color:#1e8449,stroke:#1e8449
    style C color:#2874a6,stroke:#2874a6
    style D color:#7d3c98,stroke:#7d3c98
    style E color:#b9770e,stroke:#b9770e
```

## Key Features

- **Automated Data Extraction** - Extracts voter details from PDF electoral rolls
- **Image Enhancement** - Pre-processing for improved OCR accuracy  
- **Structured Output** - Organized data in CSV/Excel format
- **Easy Configuration** - Customizable for different electoral roll formats


## 🌐 Browser version (GitHub Pages)

**Live: https://zennnez.github.io/electoral-roll-extractor/**

Drop a roll PDF on the page and download a CSV. Everything runs client-side, so **no file is ever uploaded**. It works on desktop and mobile (Chrome/Firefox/Safari) and offline after the first load.

- Stack: pdf.js (render) → OpenCV.js (box detection, watermark inpaint) → Tesseract.js (OCR) → the same field parsing as `data_processor.py`.
- Output: CSV (UTF-8 with BOM, opens correctly in Excel) with `Page`, `Box` and a `Flags` column marking rows whose EPIC/age/gender/relation failed validation. Cells are editable before download. A raw-OCR CSV is also available.
- Options: numbering mode (auto / sequential / OCR), page range, cancel, and OCR workers (**auto-detected** from CPU cores and device memory; override by typing a number; falls back to 1 worker if the device runs out of memory).
- Get roll PDFs from the ECI download page: https://voters.eci.gov.in/download-eroll
- First visit downloads the OCR engine (~15 MB); it is cached afterwards.

### Auto-publish

`.github/workflows/pages.yml` publishes `docs/` on **every push to `main`** (or via *Actions → Run workflow*). It syntax-checks the JS, downloads the version-pinned libraries with `scripts/vendor.sh` (not committed), and deploys.

One-time setup: **Settings → Pages → Build and deployment → Source: GitHub Actions**. Progress and the URL appear in the Actions tab.

### Run / test locally

```bash
bash scripts/vendor.sh                     # fetch pinned libs into docs/vendor (needs npm)
python3 -m http.server -d docs 8000     # then open http://localhost:8000
node scripts/test_browser.mjs roll.pdf truth.csv   # headless end-to-end test (needs Playwright)
```

Differences from the Python pipeline: Gaussian blur (as in `--fast-preprocess`) replaces `fastNlMeansDenoising`, which is not in OpenCV.js; the Gender pattern also matches "Gender" (the old `Gen[de]r` did not); serial numbers use the full number box rather than the last 30 px.

### EPIC reading (both versions)

The EPIC is OCR'd from a taller, 2x-upscaled crop as a single line restricted to A-Z/0-9, then validated (3 letters + 7 digits). Validated values are written to the output; if validation fails the raw OCR text is kept (and flagged in the browser version) so the row can be reviewed. Short numbers are never zero-padded. An EPIC that fails validation is **flagged but still saved**: the `Flags` column shows `EPIC` (Python and browser), and if the strict OCR read comes back empty a second, general read is tried so the cell is never left blank.

## 📋 Requirements (Python version)

- Python 3.7+
- Tesseract OCR
- Poppler utilities
- `opencv`

### Installation

- Clone the repository
  ```bash
  git clone https://github.com/zennnez/electoral-roll-extractor.git
  cd electoral-roll-extractor
  ```

- Install dependencies
  ```python
  pip install -r requirements.txt
  ```
  
- Download and install Tesseract OCR and Poppler for your system

### Configuration

Update paths in `config.py` to match your environment:

```python
# Adjust these paths according to your system
TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
POPPLER_PATH = r'C:\Program Files\poppler-25.07.0\Library\bin'
```

### Usage

- Place the electoral roll PDF you want to process inside the `electoral-roll-extractor/data/input/` directory.
- Run the script:
  ```python
  python main.py
  ```
- The pipeline will process the input PDF and generate structured outputs (CSV/Excel) in the output directory `electoral-roll-extractor/data/output/`.

#### Performance options

- `--workers N` - number of worker processes; pages are OCR'd in parallel (default: CPU count, `1` disables the pool).
- `--fast-preprocess` - use a cheap Gaussian blur instead of non-local-means denoising when detecting boxes. Check box detection on your PDFs before relying on it.
- `--debug` - save debug images (disabled by default because it slows extraction down).

### Project Structure

```
electoral-roll-extractor/
├── config.py                  # Configuration settings
├── main.py                    # Main entry point
├── requirements.txt           # Dependencies
├── extractor/
│   ├── __init__.py
│   ├── image_processor.py     # Image processing functions
│   ├── text_extractor.py      # OCR and text extraction
│   ├── data_processor.py      # Data processing and formatting
└── data/                      # Data directory for input/output
    ├── input/                 # Input PDF files
    ├── output/                # Processed data output
    └── debug/                 # Debug images and logs
```

## 👤 Author

**zennnez** · [GitHub](https://github.com/zennnez) · [Repository](https://github.com/zennnez/electoral-roll-extractor)
