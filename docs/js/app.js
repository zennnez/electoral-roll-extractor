import { OCRPool, extractPdf } from './pipeline.js';
import { processRawData, toCSV, OUTPUT_COLUMNS } from './parse.js';

const $ = (id) => document.getElementById(id);
const EXPORT_COLS = [...OUTPUT_COLUMNS, 'Page', 'Box', 'Flags'];
const RAW_COLS = ['file', 'page', 'box', 'number', 'ocr_number', 'top_right_text', 'line1', 'line2', 'line3', 'line4'];

let files = [];
let rawRows = [];
let rows = [];
let abort = null;

$('workers').value = Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 4) / 2)));

function setFiles(list) {
  files = [...list].filter((f) => /\.pdf$/i.test(f.name) || f.type === 'application/pdf');
  $('files').innerHTML = files.map((f) => `<li>${f.name.replace(/</g, '&lt;')} (${(f.size / 1048576).toFixed(1)} MB)</li>`).join('');
  $('run').disabled = !files.length;
}

$('drop').onclick = () => $('file').click();
$('file').onchange = (e) => setFiles(e.target.files);
$('drop').ondragover = (e) => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = (e) => { e.preventDefault(); $('drop').classList.remove('over'); setFiles(e.dataTransfer.files); };

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

const baseName = () => (files.length === 1 ? files[0].name.replace(/\.pdf$/i, '') : 'electoral_roll');

function render() {
  const cols = EXPORT_COLS;
  const head = `<tr>${cols.map((c) => `<th>${c}</th>`).join('')}</tr>`;
  const body = rows.map((r, i) =>
    `<tr class="${r.Flags ? 'flag' : ''}">${cols.map((c) =>
      `<td data-i="${i}" data-c="${c}" ${c === 'Flags' ? '' : 'contenteditable'}>${String(r[c] ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;')}</td>`).join('')}</tr>`).join('');
  $('tbl').innerHTML = head + body;
  const flagged = rows.filter((r) => r.Flags).length;
  $('stats').textContent = `${rows.length} voters · ${flagged} need review`;
  $('result').hidden = false;
}

$('tbl').addEventListener('input', (e) => {
  const td = e.target.closest('td');
  if (td) rows[+td.dataset.i][td.dataset.c] = td.textContent;
});

$('run').onclick = async () => {
  $('err').textContent = '';
  $('result').hidden = true;
  rawRows = [];
  abort = new AbortController();
  $('run').disabled = true; $('cancel').disabled = false;
  $('bar').hidden = false; $('bar').removeAttribute('value');
  const pool = new OCRPool(Math.max(1, Math.min(8, +$('workers').value || 2)));
  try {
    $('status').textContent = 'Loading OCR engine (first run downloads ~15 MB, then cached)…';
    await pool.init((m) => { $('status').textContent = m; });
    for (const [fi, file] of files.entries()) {
      const { rows: r, skipped } = await extractPdf(file, {
        pool, signal: abort.signal,
        numbering: $('numbering').value,
        pageFrom: +$('from').value || undefined,
        pageTo: +$('to').value || undefined,
        onProgress: ({ page, from, to, rows: n, msg }) => {
          $('bar').max = to - from + 1; $('bar').value = page - from;
          $('status').textContent = `${files.length > 1 ? `[${fi + 1}/${files.length}] ` : ''}${msg} · ${n} rows`;
        },
        onPage: ({ canvas }) => {
          const p = $('preview'); p.width = canvas.width; p.height = canvas.height;
          p.getContext('2d').drawImage(canvas, 0, 0);
        },
      });
      rawRows.push(...r);
      if (skipped.length) console.info(`${file.name}: skipped pages`, skipped);
    }
    rows = processRawData(rawRows);
    if (!rows.length) throw new Error('No voter boxes were detected. Is this a scanned elector page layout (3 columns of boxes)?');
    $('bar').value = $('bar').max;
    $('status').textContent = 'Done.';
    render();
  } catch (e) {
    $('status').textContent = '';
    if (e.name === 'AbortError') {
      $('status').textContent = 'Cancelled.';
      if (rawRows.length) { rows = processRawData(rawRows); render(); }
    } else {
      console.error(e);
      $('err').textContent = `Error: ${e.message}`;
    }
  } finally {
    await pool.terminate();
    $('run').disabled = !files.length; $('cancel').disabled = true; $('bar').hidden = true;
  }
};

$('cancel').onclick = () => abort?.abort();
$('dl').onclick = () => download(`${baseName()}.csv`, toCSV(rows, EXPORT_COLS));
$('dlraw').onclick = () => download(`${baseName()}_raw.csv`, toCSV(rawRows, RAW_COLS));

// Test hook (used by scripts/test_browser.mjs)
window.__erx = { getRows: () => rows, setFiles };

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
