"""
Configuration settings for the Electoral Roll Extractor.

This module contains all the configuration parameters used by the application,
including file paths, OCR settings, and image processing parameters.
"""
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
DEBUG_DIR = DATA_DIR / "debug"

# Create directories if they don't exist
for directory in [INPUT_DIR, OUTPUT_DIR, DEBUG_DIR]:
    os.makedirs(directory, exist_ok=True)

# OCR Configuration
TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Adjust for your system
POPPLER_PATH = r'C:\Program Files\poppler-25.07.0\Library\bin'  # Adjust for your system

# Parallelism: number of worker processes used to process PDF pages.
# 1 = run in-process (no pool). Override with --workers.
NUM_WORKERS = max(1, os.cpu_count() or 1)

# Image processing parameters
IMAGE_PARAMS = {
    # Denoising parameters
    'denoising_strength': 10,
    'template_window_size': 7,
    'search_window_size': 21,
    
    # Contour detection parameters
    'fast_blur_kernel': 3,  # Gaussian kernel used instead of NL-means when --fast-preprocess is set
    'contour_area_threshold': 100,
    'max_contours': 30,
    
    # Text extraction parameters
    'contrast_enhancement': 2.0,
    'number_width': 30,
    
    # Debug settings
    'save_debug_images': False,  # enable with --debug
    'debug_image_interval': 5  # Save debug image every nth box
}

# Data columns
INPUT_COLUMNS = ["number", "top_right_text", "line1", "line2", "line3", "line4"]
OUTPUT_COLUMNS = [
    "Part S.No", 
    "Voter Full Name", 
    "Relative's Name",
    "Relation Type", 
    "Age", 
    "Gender", 
    "House No", 
    "EPIC No",
    "Flags"  # "EPIC" = EPIC failed validation (value kept as read; please review)
]

# Logging configuration
LOG_FILE = DEBUG_DIR / "electoral_roll_extractor.log"
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
