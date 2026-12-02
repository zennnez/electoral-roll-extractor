// Library loader: tries same-origin ./vendor first (populated by the Pages
// workflow or scripts/vendor.sh), then falls back to jsDelivr. Every library is
// version-pinned so the CDN and vendored copies are identical.

export const VERSIONS = {
  pdfjs: '4.10.38',
  opencv: '4.10.0-release.1',
  tesseract: '5.1.1',
  tesseractCore: '5.1.1',
  engData: '1.0.0',
};

const CDN = 'https://cdn.jsdelivr.net/npm';
const VENDOR = new URL('../vendor/', import.meta.url).href;

export const SOURCES = {
  pdfjs: [`${VENDOR}pdfjs/`, `${CDN}/pdfjs-dist@${VERSIONS.pdfjs}/build/`],
  opencv: [`${VENDOR}opencv/opencv.js`, `${CDN}/@techstark/opencv-js@${VERSIONS.opencv}/dist/opencv.js`],
  tesseract: [`${VENDOR}tesseract/`, `${CDN}/tesseract.js@${VERSIONS.tesseract}/dist/`],
  tesseractCore: [`${VENDOR}tesseract-core/`, `${CDN}/tesseract.js-core@${VERSIONS.tesseractCore}/`],
  lang: [`${VENDOR}lang/`, `${CDN}/@tesseract.js-data/eng@${VERSIONS.engData}/4.0.0_best_int/`],
};

async function reachable(url) {
  try {
    const r = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    return r.ok;
  } catch {
    return false;
  }
}

/** First candidate whose probe file answers 200. Falls back to the last candidate. */
async function pick(candidates, probe = '') {
  for (const base of candidates.slice(0, -1)) {
    if (await reachable(base + probe)) return base;
  }
  return candidates[candidates.length - 1];
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.crossOrigin = 'anonymous';
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Failed to load ${src}`));
    document.head.appendChild(s);
  });
}

async function loadScriptWithFallback(candidates) {
  let lastErr;
  for (const src of candidates) {
    try {
      await loadScript(src);
      return src;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr;
}

let pdfjsP, cvP, tessP;

export function loadPdfjs() {
  pdfjsP ??= (async () => {
    let lastErr;
    for (const base of SOURCES.pdfjs) {
      try {
        const lib = await import(`${base}pdf.min.mjs`);
        lib.GlobalWorkerOptions.workerSrc = `${base}pdf.worker.min.mjs`;
        return lib;
      } catch (e) {
        lastErr = e;
      }
    }
    pdfjsP = null;
    throw new Error(`pdf.js could not be loaded: ${lastErr?.message}`);
  })();
  return pdfjsP;
}

export function loadOpenCV() {
  cvP ??= (async () => {
    try {
      await loadScriptWithFallback(SOURCES.opencv);
    } catch (e) {
      cvP = null;
      throw new Error(`OpenCV.js could not be loaded: ${e.message}`);
    }
    // @techstark build exposes either a ready module, a promise, or a module
    // awaiting onRuntimeInitialized — handle all three.
    let cv = window.cv;
    // The module object is itself a thenable; awaiting it directly resolves to itself
    // forever and freezes the page. Strip .then inside the callback to break the cycle.
    if (typeof cv?.then === 'function') {
      cv = await new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('OpenCV.js init timed out')), 120000);
        cv.then((m) => { clearTimeout(t); delete m.then; resolve(m); });
      });
    } else if (!cv.Mat) {
      await new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('OpenCV.js init timed out')), 120000);
        cv.onRuntimeInitialized = () => { clearTimeout(t); resolve(); };
      });
    }
    window.cv = cv;
    return cv;
  })();
  return cvP;
}

export function loadTesseract() {
  tessP ??= (async () => {
    const base = await pick(SOURCES.tesseract, 'tesseract.min.js');
    try {
      await loadScriptWithFallback([`${base}tesseract.min.js`,
        ...SOURCES.tesseract.filter((b) => b !== base).map((b) => `${b}tesseract.min.js`)]);
    } catch (e) {
      tessP = null;
      throw new Error(`tesseract.js could not be loaded: ${e.message}`);
    }
    const workerBase = await pick(SOURCES.tesseract, 'worker.min.js');
    const corePath = await pick(SOURCES.tesseractCore, 'tesseract-core-simd-lstm.wasm.js');
    const langPath = await pick(SOURCES.lang, 'eng.traineddata.gz');
    return {
      Tesseract: window.Tesseract,
      options: { workerPath: `${workerBase}worker.min.js`, corePath, langPath, gzip: true },
    };
  })();
  return tessP;
}
