// Port of main.py + extractor/image_processor.py + extractor/text_extractor.py
// pdf2image/Poppler -> pdf.js, cv2 -> OpenCV.js, pytesseract -> tesseract.js.

import { loadPdfjs, loadOpenCV, loadTesseract } from './libs.js';

export const IMAGE_PARAMS = {
  contourAreaThreshold: 100,
  maxContours: 30,
  contrastEnhancement: 2.0,
  targetWidthPx: 2000,
  maxDpi: 200,
};

// ---------- small helpers ----------

/** Run fn with a list that collects Mats/MatVectors; always frees them. */
function withMats(fn) {
  const bag = [];
  const track = (m) => { bag.push(m); return m; };
  try {
    return fn(track);
  } finally {
    for (const m of bag) { try { m.delete(); } catch { /* already freed */ } }
  }
}

function clampRect(x, y, w, h, W, H) {
  const x0 = Math.max(0, Math.round(x));
  const y0 = Math.max(0, Math.round(y));
  const x1 = Math.min(W, Math.round(x + w));
  const y1 = Math.min(H, Math.round(y + h));
  return x1 > x0 && y1 > y0 ? { x: x0, y: y0, width: x1 - x0, height: y1 - y0 } : null;
}

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

/** RGB/RGBA/Gray Mat -> canvas (tesseract.js input). */
function matToCanvas(cv, mat) {
  return withMats((t) => {
    let rgba = mat;
    if (mat.channels() === 3) { rgba = t(new cv.Mat()); cv.cvtColor(mat, rgba, cv.COLOR_RGB2RGBA); }
    else if (mat.channels() === 1) { rgba = t(new cv.Mat()); cv.cvtColor(mat, rgba, cv.COLOR_GRAY2RGBA); }
    const c = makeCanvas(rgba.cols, rgba.rows);
    c.getContext('2d').putImageData(
      new ImageData(new Uint8ClampedArray(rgba.data), rgba.cols, rgba.rows), 0, 0);
    return c;
  });
}

const yieldUI = () => new Promise((r) => setTimeout(r, 0));

// ---------- image processing (image_processor.py) ----------

/** gray -> denoise -> Otsu binary inverse. fastNlMeansDenoising isn't in OpenCV.js; Gaussian blur (same as Python's --fast-preprocess) stands in. */
function preprocess(cv, rgba, t) {
  const gray = t(new cv.Mat());
  cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
  const den = t(new cv.Mat());
  cv.GaussianBlur(gray, den, new cv.Size(3, 3), 0);
  const thresh = new cv.Mat();
  cv.threshold(den, thresh, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
  return thresh;
}

function findBoxes(cv, bin) {
  return withMats((t) => {
    const contours = t(new cv.MatVector());
    const hier = t(new cv.Mat());
    cv.findContours(bin, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    const items = [];
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      items.push({ area: cv.contourArea(c), rect: cv.boundingRect(c) });
      c.delete();
    }
    items.sort((a, b) => b.area - a.area);
    return items.slice(0, IMAGE_PARAMS.maxContours).map((i) => i.rect);
  });
}

function filterElectorBoxes(boxes, W, H) {
  return boxes.filter(({ width: w, height: h }) =>
    w >= 0.20 * W && w <= 0.45 * W &&
    h >= 0.05 * H && h <= 0.15 * H &&
    w / Math.max(h, 1) >= 1.8 && w / Math.max(h, 1) <= 3.5);
}

function sortReadingOrder(boxes) {
  if (!boxes.length) return [];
  const hs = boxes.map((b) => b.height).sort((a, b) => a - b);
  const bucket = Math.max(1, Math.floor(hs[Math.floor(hs.length / 2)] / 2));
  return [...boxes].sort((a, b) =>
    Math.floor(a.y / bucket) - Math.floor(b.y / bucket) || a.x - b.x);
}

/** Largest contour in the top-left third of the box = serial-number box. */
function findInnerBox(cv, binRoi) {
  return withMats((t) => {
    const w3 = Math.max(1, Math.floor(binRoi.cols / 3));
    const h3 = Math.max(1, Math.floor(binRoi.rows / 3));
    const tl = t(binRoi.roi(new cv.Rect(0, 0, w3, h3)).clone());
    const contours = t(new cv.MatVector());
    const hier = t(new cv.Mat());
    cv.findContours(tl, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    let best = null, bestArea = -1;
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      const a = cv.contourArea(c);
      if (a > bestArea) { bestArea = a; best = cv.boundingRect(c); }
      c.delete();
    }
    return best;
  });
}

/** Same morphology + TELEA inpaint as remove_watermark(). Returns new RGB Mat. */
function removeWatermark(cv, rgb) {
  return withMats((t) => {
    const gray = t(new cv.Mat());
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
    const thresh = t(new cv.Mat());
    cv.threshold(gray, thresh, 180, 255, cv.THRESH_BINARY_INV);
    const kernel = t(cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3)));
    const dil = t(new cv.Mat());
    cv.dilate(thresh, dil, kernel, new cv.Point(-1, -1), 2);
    const contours = t(new cv.MatVector());
    const hier = t(new cv.Mat());
    cv.findContours(dil, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    const mask = t(cv.Mat.zeros(gray.rows, gray.cols, cv.CV_8UC1));
    const white = new cv.Scalar(255, 255, 255, 255);
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      if (cv.contourArea(c) > IMAGE_PARAMS.contourAreaThreshold) cv.drawContours(mask, contours, i, white, -1);
      c.delete();
    }
    const out = new cv.Mat();
    cv.inpaint(rgb, mask, out, 3, cv.INPAINT_TELEA);
    return out;
  });
}

/** PIL ImageEnhance.Contrast equivalent on an RGB Mat (in place copy). */
function enhanceContrast(cv, rgb, factor) {
  const out = rgb.clone();
  const d = out.data;
  let sum = 0;
  const n = d.length / 3;
  for (let i = 0; i < d.length; i += 3) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  const mean = Math.round(sum / Math.max(n, 1));
  for (let i = 0; i < d.length; i++) d[i] = Math.max(0, Math.min(255, mean + factor * (d[i] - mean)));
  return out;
}

/**
 * Serial-number crop. Python OCR'd only the rightmost 30px (cut 3–4 digit
 * serials); we crop the inked span of the whole inner box with a small margin.
 */
function numberCrop(cv, clean, rect) {
  return withMats((t) => {
    const r = clampRect(rect.x + 2, rect.y + 2, rect.width - 4, rect.height - 4, clean.cols, clean.rows);
    if (!r) return null;
    const roi = t(enhanceContrast(cv, clean.roi(new cv.Rect(r.x, r.y, r.width, r.height)), IMAGE_PARAMS.contrastEnhancement));
    const gray = t(new cv.Mat());
    cv.cvtColor(roi, gray, cv.COLOR_RGB2GRAY);
    const bin = t(new cv.Mat());
    cv.threshold(gray, bin, 200, 255, cv.THRESH_BINARY_INV);
    let left = -1, right = -1;
    for (let x = 0; x < bin.cols; x++) {
      let ink = false;
      for (let y = 0; y < bin.rows; y++) if (bin.ucharPtr(y, x)[0]) { ink = true; break; }
      if (ink) { if (left < 0) left = x; right = x; }
    }
    if (right < 0) return null;
    const c = clampRect(left - 8, 0, right - left + 16, roi.rows, roi.cols, roi.rows);
    return matToCanvas(cv, roi.roi(new cv.Rect(c.x, c.y, c.width, c.height)));
  });
}

function regionCanvas(cv, clean, x, y, w, h, scale = 1) {
  const r = clampRect(x, y, w, h, clean.cols, clean.rows);
  if (!r || r.width < 4 || r.height < 4) return null;
  const roi = clean.roi(new cv.Rect(r.x, r.y, r.width, r.height));
  try {
    if (scale === 1) return matToCanvas(cv, roi);
    const big = new cv.Mat();
    try {
      cv.resize(roi, big, new cv.Size(0, 0), scale, scale, cv.INTER_CUBIC);
      return matToCanvas(cv, big);
    } finally { big.delete(); }
  } finally { roi.delete(); }
}

// ---------- OCR ----------

export class OCRPool {
  constructor(size) { this.size = size; }

  async init(onStatus) {
    const { Tesseract, options } = await loadTesseract();
    this.text = Tesseract.createScheduler();
    this.digits = Tesseract.createScheduler();
    this.epic = Tesseract.createScheduler();
    const nDigits = Math.max(1, Math.round(this.size / 2));
    const mk = async (params) => {
      const w = await Tesseract.createWorker('eng', 1, options);
      await w.setParameters(params);
      return w;
    };
    for (let i = 0; i < this.size; i++) {
      onStatus?.(`Starting OCR worker ${i + 1}/${this.size + nDigits}…`);
      this.text.addWorker(await mk({ tessedit_pageseg_mode: '6' }));
    }
    for (let i = 0; i < nDigits; i++) {
      onStatus?.(`Starting OCR worker ${this.size + i + 1}/${this.size + nDigits}…`);
      this.digits.addWorker(await mk({ tessedit_pageseg_mode: '7', tessedit_char_whitelist: '0123456789' }));
      this.epic.addWorker(await mk({ tessedit_pageseg_mode: '7', tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789' }));
    }
  }

  async read(scheduler, canvas) {
    if (!canvas) return '';
    try {
      const { data } = await scheduler.addJob('recognize', canvas);
      return (data.text || '').trim();
    } catch (e) {
      console.warn('OCR job failed', e);
      return '';
    }
  }

  readText(c) { return this.read(this.text, c); }
  readDigits(c) { return this.read(this.digits, c); }
  readEpic(c) { return this.read(this.epic, c); }

  async terminate() {
    await Promise.allSettled([this.text?.terminate(), this.digits?.terminate(), this.epic?.terminate()]);
  }
}

// ---------- page + document ----------

function renderScale(page) {
  const vp = page.getViewport({ scale: 1 });
  const dpi = Math.max(72, Math.min(IMAGE_PARAMS.maxDpi, Math.floor(IMAGE_PARAMS.targetWidthPx * 72 / vp.width)));
  return dpi / 72;
}

async function renderPage(page) {
  const viewport = page.getViewport({ scale: renderScale(page) });
  const canvas = document.createElement('canvas');
  canvas.width = Math.floor(viewport.width);
  canvas.height = Math.floor(viewport.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  await page.render({ canvasContext: ctx, viewport }).promise;
  return canvas;
}

/** Detect boxes and build OCR crops for one rendered page (sync OpenCV work). */
function analysePage(cv, canvas) {
  return withMats((t) => {
    const rgba = t(cv.imread(canvas));
    const rgb = t(new cv.Mat());
    cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
    const bin = t(preprocess(cv, rgba, t));
    const raw = findBoxes(cv, bin);
    const boxes = sortReadingOrder(filterElectorBoxes(raw, rgba.cols, rgba.rows));
    const jobs = [];
    boxes.forEach((box, idx) => {
      const binRoi = t(bin.roi(box));
      const inner = findInnerBox(cv, binRoi);
      if (!inner) return;
      const clean = t(removeWatermark(cv, t(rgb.roi(box))));
      const { width: w, height: h } = box;
      const { x: ix, y: iy, width: iw, height: ih } = inner;
      const textY = iy + ih + 5;
      jobs.push({
        idx,
        box,
        inner,
        numberCanvas: numberCrop(cv, clean, inner),
        // taller than the serial box so descenders (J, Q) aren't clipped; 2x upscale helps small fonts
        epicCanvas: regionCanvas(cv, clean, iw + 10, 0, w - iw - 10, Math.min(h - 4, Math.round(ih * 1.5)), 2),
        mainCanvas: regionCanvas(cv, clean, 5, textY, Math.floor(w * 0.72), h - textY - 5),
      });
    });
    return { boxes, rawCount: raw.length, jobs };
  });
}

/** Most common (ocr - index) offset on a page; robust to a few misreads. */
function pageStart(entries) {
  const votes = new Map();
  entries.forEach((e, i) => {
    const n = parseInt(e.ocr_number, 10);
    if (Number.isFinite(n)) votes.set(n - i, (votes.get(n - i) || 0) + 1);
  });
  let best = null, bestVotes = 0;
  for (const [k, v] of votes) if (v > bestVotes) { best = k; bestVotes = v; }
  return { start: best, votes: bestVotes };
}

/**
 * Extract raw rows from one PDF.
 * opts: {pool, numbering: 'auto'|'sequential'|'ocr', pageFrom, pageTo, signal,
 *        onProgress({page, pages, boxes, rows, msg}), onPage({canvas, boxes, page})}
 */
export async function extractPdf(file, opts) {
  const { pool, numbering = 'auto', signal, onProgress, onPage } = opts;
  const [pdfjs, cv] = await Promise.all([loadPdfjs(), loadOpenCV()]);
  const doc = await pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
  const pages = doc.numPages;
  const from = Math.max(1, opts.pageFrom || 1);
  const to = Math.min(pages, opts.pageTo || pages);
  const rows = [];
  const skipped = [];
  let prevNumber = null;

  try {
    for (let p = from; p <= to; p++) {
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
      onProgress?.({ page: p, from, to, pages, rows: rows.length, msg: `Rendering page ${p}/${to}` });
      const page = await doc.getPage(p);
      const canvas = await renderPage(page);
      page.cleanup();
      await yieldUI();

      const { boxes, jobs } = analysePage(cv, canvas);
      onPage?.({ canvas, boxes, page: p });
      if (!jobs.length) { skipped.push(p); continue; }

      onProgress?.({ page: p, from, to, pages, rows: rows.length, msg: `OCR page ${p}/${to} · ${jobs.length} boxes` });
      const results = await Promise.all(jobs.map(async (j) => {
        const [ocrNumber, epic, main] = await Promise.all([
          pool.readDigits(j.numberCanvas), pool.readEpic(j.epicCanvas), pool.readText(j.mainCanvas),
        ]);
        // Never lose the EPIC: if the strict A-Z/0-9 read is short/empty, also try the
        // general OCR on the same crop and keep the longer alphanumeric result.
        let epicText = epic;
        if (epicText.replace(/[^A-Za-z0-9]/g, '').length < 10) {
          const alt = await pool.readText(j.epicCanvas);
          if (alt.replace(/[^A-Za-z0-9]/g, '').length > epicText.replace(/[^A-Za-z0-9]/g, '').length) epicText = alt;
        }
        return { j, ocrNumber: ocrNumber.replace(/\D/g, ''), epic: epicText, main };
      }));
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');

      const pageRows = [];
      for (const { j, ocrNumber, epic, main } of results) {
        const lines = main.split('\n').map((l) => l.trim()).filter(Boolean);
        if ([ocrNumber, epic, ...lines].join(' ').trim().length < 5) continue; // empty / fake box
        while (lines.length < 4) lines.push('');
        pageRows.push({
          ocr_number: ocrNumber, top_right_text: epic,
          line1: lines[0], line2: lines[1], line3: lines[2], line4: lines[3],
          full_text: lines.slice(0, Math.max(4, lines.length)).join('\n'), // untruncated; parsed by label
          page: p, box: j.idx + 1, file: file.name,
        });
      }
      if (!pageRows.length) { skipped.push(p); continue; }

      // numbering
      let start;
      if (numbering === 'sequential') {
        start = prevNumber !== null ? prevNumber + 1 : 1;
      } else {
        const { start: s, votes } = pageStart(pageRows);
        const seq = prevNumber !== null ? prevNumber + 1 : null;
        // auto: trust OCR consensus when >=2 boxes agree, else continue the sequence
        if (numbering === 'ocr') start = s ?? seq ?? 1;
        else start = votes >= 2 ? s : (seq ?? s ?? 1);
      }
      pageRows.forEach((r, i) => { r.number = String(start + i); });
      prevNumber = start + pageRows.length - 1;
      rows.push(...pageRows);
      await yieldUI();
    }
  } finally {
    doc.destroy();
  }
  return { rows, pages, skipped };
}
