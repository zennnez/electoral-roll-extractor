"""
Electoral Roll Data Extractor

This script extracts voter information from electoral roll PDFs, processes
the extracted data, and outputs structured information to CSV and Excel files.
It processes all PDF files in the input directory and creates corresponding output files with the same base filename.

Usage:
    python main.py [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR] [--debug] [--numocr]
                   [--workers N] [--fast-preprocess]
"""
import os
import re
import sys
import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pdf2image
import pytesseract
from tqdm import tqdm

# Import configuration
import config

# Import project modules
from extractor.image_processor import (
    preprocess_image, 
    find_boxes, 
    find_inner_boxes,
    create_debug_image
)
from extractor.text_extractor import process_voter_box, fix_page_ocr_numbers
from extractor.data_processor import process_raw_data

def setup_logging(debug=False):
    """Configure logging for the application."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.handlers.clear()

    # Create handlers
    file_handler = logging.FileHandler(config.LOG_FILE)
    console_handler = logging.StreamHandler()

    # Set log levels
    file_handler.setLevel(logging.DEBUG)
    console_level = logging.DEBUG if debug else getattr(logging, config.LOG_LEVEL)
    console_handler.setLevel(console_level)

    # Create formatter
    formatter = logging.Formatter(config.LOG_FORMAT)
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return root_logger


def configure_environment(input_dir=None):
    """Configure the environment for OCR and image processing."""
    logger = logging.getLogger(__name__)

    # Set Tesseract path
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    logger.info(f"Tesseract path set to: {config.TESSERACT_CMD}")

    # Verify PDF directory exists
    target_input_dir = Path(input_dir) if input_dir else Path(config.INPUT_DIR)
    if not target_input_dir.exists():
        logger.error(f"PDF directory not found: {target_input_dir}")
        raise FileNotFoundError(f"PDF directory not found: {target_input_dir}")

    # Verify Poppler path exists (if provided)
    if config.POPPLER_PATH and not Path(config.POPPLER_PATH).exists():
        logger.warning(f"Poppler path not found: {config.POPPLER_PATH}")

    logger.info("Environment configured successfully")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Electoral Roll Data Extractor")
    
    parser.add_argument(
        "--input-dir", 
        type=str,
        default=str(config.INPUT_DIR),
        help="Directory containing electoral roll PDF files"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=str,
        default=str(config.OUTPUT_DIR),
        help="Directory to save output files"
    )
    
    parser.add_argument(
        "--debug", 
        action="store_true",
        help="Enable debug mode with additional output and visualizations"
    )
    
    parser.add_argument(
        "--numocr",
        action="store_true",
        help="Use OCR numbers instead of sequential numbering"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=config.NUM_WORKERS,
        help="Number of worker processes for page processing (1 = no pool, default: CPU count)"
    )

    parser.add_argument(
        "--fast-preprocess",
        action="store_true",
        help="Use a cheap blur instead of NL-means denoising for box detection"
    )
    
    return parser.parse_args()


def get_pdf_files(input_dir):
    """
    Get all PDF files from the input directory.
    
    Args:
        input_dir: Path to the directory containing PDF files.
        
    Returns:
        List of PDF file paths.
    """
    logger = logging.getLogger(__name__)
    input_path = Path(input_dir)
    
    if not input_path.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return []
    
    pdf_files = sorted(input_path.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in {input_dir}")
    
    return pdf_files


def generate_output_paths(pdf_path, output_dir):
    """
    Generate output file paths based on the PDF filename.

    Args:
        pdf_path: Path to the PDF file.
        output_dir: Directory to save output files.

    Returns:
        Tuple of (csv_path, excel_path).
    """
    pdf_name = Path(pdf_path).stem
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"{pdf_name}.csv"
    excel_path = output_path / f"{pdf_name}.xlsx"

    return csv_path, excel_path


def get_target_dpi(pdf_path, target_width_px=2000, default_dpi=200):
    """Compute a DPI that keeps rendered page width near target_width_px (capped at default_dpi)."""
    try:
        info = pdf2image.pdfinfo_from_path(str(pdf_path), poppler_path=config.POPPLER_PATH)
        match = re.search(r"([\d.]+)\s*x\s*([\d.]+)", str(info.get("Page size", "")))
        if match:
            page_width_pts = float(match.group(1))
            if page_width_pts > 0:
                return max(72, min(default_dpi, int(target_width_px * 72 / page_width_pts)))
    except Exception:
        pass
    return default_dpi


def filter_elector_boxes(boxes, img_shape):
    """Keep only contours whose dimensions and aspect ratio match an elector card box."""
    img_h, img_w = img_shape[:2]
    return [
        (x, y, w, h)
        for (x, y, w, h) in boxes
        if (
            0.20 * img_w <= w <= 0.45 * img_w
            and 0.05 * img_h <= h <= 0.15 * img_h
            and 1.8 <= (w / max(h, 1)) <= 3.5
        )
    ]


def sort_boxes_reading_order(boxes):
    """Sort boxes top-to-bottom by row, then left-to-right, tolerating minor vertical jitter."""
    if not boxes:
        return []
    row_bucket = max(1, int(np.median([h for _, _, _, h in boxes]) // 2))
    return sorted(boxes, key=lambda b: (b[1] // row_bucket, b[0]))


def _init_worker(tesseract_cmd, limit_threads):
    """Per-process setup for page workers (also required under Windows 'spawn')."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    if limit_threads:
        # One page per process: stop Tesseract/OpenCV from oversubscribing the CPU
        os.environ["OMP_THREAD_LIMIT"] = "1"
        cv2.setNumThreads(1)


def process_page(pdf_path, page_num, dpi, use_ocr_numbers, save_debug, fast_preprocess):
    """
    Render and OCR a single PDF page.

    Runs in a worker process, so it returns plain data (including log messages)
    instead of touching shared state. Sequential voter numbers are assigned later
    by assign_sequential_numbers(), because they depend on the previous page.

    Returns:
        dict with page, entries, total_boxes, raw_contours and log lines.
    """
    logs = []
    result = {"page": page_num, "entries": [], "total_boxes": 0, "raw_contours": 0, "logs": logs}

    images = pdf2image.convert_from_path(
        pdf_path,
        dpi=dpi,
        first_page=page_num,
        last_page=page_num,
        poppler_path=config.POPPLER_PATH
    )
    if not images:
        raise RuntimeError(f"Poppler returned no image for page {page_num} of {pdf_path}")
    img = cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)

    # Preprocess the image
    preprocessed = preprocess_image(img, fast=fast_preprocess)

    # Find candidate boxes and filter to actual elector boxes
    raw_boxes = find_boxes(preprocessed)
    boxes = filter_elector_boxes(raw_boxes, img.shape)
    result["raw_contours"] = len(raw_boxes)

    if not boxes:
        logs.append((logging.INFO, f"Skipping page {page_num}: no elector boxes detected (roll info / non-elector page)"))
        return result

    result["total_boxes"] = len(boxes)
    logs.append((logging.INFO, f"Found {len(boxes)} elector boxes on page {page_num} (out of {len(raw_boxes)} contours)"))

    # Sort boxes top-to-bottom, left-to-right
    boxes = sort_boxes_reading_order(boxes)

    # Save debug image of detected elector boxes
    if save_debug:
        debug_img = create_debug_image(img, boxes)
        debug_path = os.path.join(config.DEBUG_DIR, f"page_{page_num}_boxes.png")
        cv2.imwrite(debug_path, debug_img)

    page_data = []
    for box_idx, box in enumerate(boxes):
        x, y, w, h = box

        # Extract region of interest
        roi = preprocessed[y:y+h, x:x+w]

        # Find inner box (voter number box)
        inner_boxes = find_inner_boxes(roi)
        if not inner_boxes:
            continue
        inner_box = inner_boxes[0]

        box_data = process_voter_box(
            img=img,
            box=box,
            inner_box=inner_box,
            current_box_index=box_idx,
            page_number=page_num,
            prev_box_data=None,  # sequential numbers are fixed up after all pages are done
            use_ocr_numbers=use_ocr_numbers
        )

        # Only keep valid boxes
        if box_data is None:
            continue

        box_data["page"] = page_num
        box_data["box"] = box_idx + 1
        page_data.append(box_data)

        # Save debug image at intervals
        if save_debug and box_idx % config.IMAGE_PARAMS["debug_image_interval"] == 0:
            debug_img = create_debug_image(img, [box], 0, inner_box)
            debug_path = os.path.join(config.DEBUG_DIR, f"page_{page_num}_box_{box_idx+1}.png")
            cv2.imwrite(debug_path, debug_img)

    # Fix OCR numbers for the entire page if using OCR mode
    if use_ocr_numbers and page_data:
        page_data = fix_page_ocr_numbers(page_data)

    result["entries"] = page_data
    logs.append((logging.INFO, f"Processed {len(page_data)} valid voter boxes out of {len(boxes)} elector boxes on page {page_num}"))
    return result


def assign_sequential_numbers(entries):
    """
    Number entries sequentially across pages (same rule as before parallelisation):
    the first valid entry keeps its box position, every later one is previous + 1.
    """
    prev = None
    for entry in entries:
        if prev is None:
            entry["number"] = str(entry["box"])
        else:
            entry["number"] = str(int(prev["number"]) + 1)
        prev = entry
    return entries


def extract_data_from_pdf(pdf_path, use_ocr_numbers=False, workers=1, fast_preprocess=False):
    """
    Extract voter information from a PDF file.

    Args:
        pdf_path: Path to the PDF file.
        use_ocr_numbers: Whether to use OCR numbers instead of sequential numbering
        workers: Number of worker processes (1 runs pages in-process)
        fast_preprocess: Use a cheap blur instead of NL-means denoising for box detection

    Returns:
        A list of dictionaries containing extracted voter information.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Starting data extraction from: {pdf_path}")
    logger.info(f"Using {'OCR' if use_ocr_numbers else 'sequential'} numbers")

    # Pages are rendered one at a time inside process_page() at an adaptive DPI
    # so oversized PDFs don't blow up memory/runtime
    dpi = get_target_dpi(pdf_path)
    info = pdf2image.pdfinfo_from_path(str(pdf_path), poppler_path=config.POPPLER_PATH)
    num_pages = int(info["Pages"])
    workers = max(1, min(workers, num_pages))
    logger.info(f"Processing {num_pages} pages (dpi={dpi}, workers={workers})")

    save_debug = config.IMAGE_PARAMS["save_debug_images"]
    page_args = [
        (str(pdf_path), page_num, dpi, use_ocr_numbers, save_debug, fast_preprocess)
        for page_num in range(1, num_pages + 1)
    ]

    results = []
    if workers == 1:
        for args in tqdm(page_args, desc="Processing pages"):
            results.append(process_page(*args))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(config.TESSERACT_CMD, True)
        ) as pool:
            futures = {pool.submit(process_page, *args): args[1] for args in page_args}
            for future in tqdm(as_completed(futures), total=num_pages, desc="Processing pages"):
                try:
                    results.append(future.result())
                except Exception:
                    logger.error(f"Page {futures[future]} of {pdf_path} failed")
                    for f in futures:
                        f.cancel()
                    raise

    # Aggregate in page order
    all_data = []
    total_boxes = 0
    first_valid_page = None
    last_valid_page = None
    skipped_pages = []

    for result in sorted(results, key=lambda r: r["page"]):
        page_num = result["page"]
        for level, message in result["logs"]:
            logger.log(level, message)
        total_boxes += result["total_boxes"]

        if not result["entries"]:
            if result["total_boxes"]:
                logger.info(f"Skipping page {page_num}: no valid voter entries extracted")
            skipped_pages.append(page_num)
            continue

        if first_valid_page is None:
            first_valid_page = page_num
            logger.info(f"Detected first valid elector page: page {first_valid_page}")
        last_valid_page = page_num
        all_data.extend(result["entries"])

    if not use_ocr_numbers:
        assign_sequential_numbers(all_data)

    logger.info(
        f"Extraction complete. Found {len(all_data)} valid voter entries out of {total_boxes} elector boxes "
        f"across {num_pages} pages (valid pages: {first_valid_page}-{last_valid_page}, skipped pages: {skipped_pages})"
    )
    return all_data


def save_raw_data(data, csv_path):
    """
    Save raw extracted data to a CSV file.
    
    Args:
        data: List of dictionaries containing extracted data.
        csv_path: Path to save the CSV file.
        
    Returns:
        The DataFrame containing the raw data.
    """
    logger = logging.getLogger(__name__)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv(csv_path, index=False)
    logger.info(f"Raw data saved to: {csv_path}")
    
    return df


def process_and_save_output(df, excel_path):
    """
    Process raw data and save structured output to Excel.
    
    Args:
        df: DataFrame containing raw extracted data.
        excel_path: Path to save the Excel file.
        
    Returns:
        The processed DataFrame.
    """
    logger = logging.getLogger(__name__)
    
    # Process the raw data
    processed_df = process_raw_data(df, config.INPUT_COLUMNS)
    
    # Select output columns
    output_df = processed_df[config.OUTPUT_COLUMNS]
    
    # Save to Excel
    output_df.to_excel(excel_path, index=False)
    logger.info(f"Processed data saved to: {excel_path}")
    
    return output_df


def main():
    """Main execution function."""
    args = parse_arguments()
    if args.debug:
        config.IMAGE_PARAMS["save_debug_images"] = True

    # Set up logging
    logger = setup_logging(debug=args.debug)

    try:
        # Configure environment
        configure_environment(args.input_dir)
        
        # Get all PDF files from input directory
        pdf_files = get_pdf_files(args.input_dir)
        
        if not pdf_files:
            logger.error("No PDF files found in the input directory")
            return 1
        
        # Process each PDF file
        total_processed = 0
        successful_files = []
        failed_files = []
        
        for pdf_file in pdf_files:
            try:
                logger.info(f"Processing file: {pdf_file.name}")
                
                # Generate output paths for this file
                csv_path, excel_path = generate_output_paths(pdf_file, args.output_dir)
                
                # Extract data from PDF
                data = extract_data_from_pdf(
                    pdf_file,
                    use_ocr_numbers=args.numocr,
                    workers=args.workers,
                    fast_preprocess=args.fast_preprocess
                )
                
                if not data:
                    logger.warning(f"No data extracted from {pdf_file.name}")
                    failed_files.append(pdf_file.name)
                    continue
                
                # Save raw data to CSV
                raw_df = save_raw_data(data, csv_path)
                
                # Process and save output
                output_df = process_and_save_output(raw_df, excel_path)
                
                # Log success for this file
                logger.info(f"Successfully processed {pdf_file.name}: {len(output_df)} voter entries")
                successful_files.append(pdf_file.name)
                total_processed += len(output_df)
                
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}", exc_info=True)
                failed_files.append(pdf_file.name)
                continue
        
        # Print final summary
        logger.info("=" * 60)
        logger.info(f"Electoral Roll Data Extraction Complete")
        logger.info(f"Total PDF files found: {len(pdf_files)}")
        logger.info(f"Successfully processed: {len(successful_files)}")
        logger.info(f"Failed to process: {len(failed_files)}")
        logger.info(f"Total voter entries processed: {total_processed}")
        
        if successful_files:
            logger.info(f"Successfully processed files: {', '.join(successful_files)}")
        
        if failed_files:
            logger.warning(f"Failed to process files: {', '.join(failed_files)}")
        
        logger.info(f"Output files saved to: {args.output_dir}")
        logger.info("=" * 60)
        
        return 0 if not failed_files else 1
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
