// Port of extractor/data_processor.py — pure functions, no DOM, no deps.
// Kept behaviourally close to the Python version, with the fixes noted inline.

export const OUTPUT_COLUMNS = [
  'Part S.No', 'Voter Full Name', "Relative's Name", 'Relation Type',
  'Age', 'Gender', 'House No', 'EPIC No',
];

const titleCase = (s) =>
  s.split(/\s+/).filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ');

/** "Name : Ramesh Kumar" -> "Ramesh Kumar" (drops first word). */
export function extractAndFormatName(text) {
  if (typeof text !== 'string') return '';
  const cleaned = text.replace(/[^a-zA-Z\s]/g, '').replace(/\s+/g, ' ').trim();
  const parts = cleaned.split(' ');
  return parts.length > 1 ? titleCase(parts.slice(1).join(' ')) : '';
}

/** "Father's Name: Suresh" -> ["Suresh", "FTHR"]  (label matching ported from latest data_processor.py) */
export function extractNameAndRelation(text) {
  if (typeof text !== 'string') return ['', ''];
  const cleaned = text.replace(/[^a-zA-Z\s]/g, ' ').replace(/\s+/g, ' ').trim().toLowerCase();
  // \b avoids matching "others" inside "mothers"
  const m = cleaned.match(/\b(?:father|husband|mother|others)(?:\s*s)?(?:\s+name)?\s*(.*)/);
  const name = titleCase(m ? m[1].trim() : '');
  let relation = '';
  if (/\bfather\b/.test(cleaned)) relation = 'FTHR';
  else if (/\bhusband\b/.test(cleaned)) relation = 'HSBN';
  else if (/\bmother/.test(cleaned)) relation = 'MTHR';
  else if (/\bwife\b/.test(cleaned)) relation = 'WIFE'; // addition
  else if (/\bothers?\b/.test(cleaned)) relation = 'OTHR';
  return [name, relation];
}

/** "House Number : 12-A" -> "12-A". Python lower-cased the result; we keep original case. */
export function extractHouseNumber(text) {
  if (typeof text !== 'string') return '';
  const cleaned = text.replace(/[^a-zA-Z0-9\s-]/g, ' ').replace(/\s+/g, ' ').trim();
  const m = cleaned.match(/house\s*number.*?[:\s](.*)/i);
  if (!m) return '';
  const entry = m[1].trim();
  if (entry === '' || entry === '-') return entry;
  return entry.replace(/^[\s-]+|[\s-]+$/g, '').toUpperCase();
}

export function cleanNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const digits = String(value).split('.')[0].replace(/\D/g, '');
  return digits ? parseInt(digits, 10) : null;
}

export function extractAge(text) {
  if (typeof text !== 'string') return null;
  const m = text.match(/\bAg[ea]\s*[:!l+-]?\s*(\d+)/i);
  return m ? parseInt(m[1], 10) : null;
}

export function extractGender(text) {
  if (typeof text !== 'string') return null;
  // Python's /Gen[de]r/ never matched "Gender" (one char between n and r); widened here.
  const m = text.match(/Ge?n[a-z]{1,3}r\s*[:!l+]\s*(\w+)/i);
  if (m) {
    const g = m[1].toLowerCase();
    // check "fe" first: "female" also contains "ma"
    if (/fe/.test(g)) return 'F';
    if (/ma/.test(g)) return 'M';
    if (/^(th|tg|o)/.test(g)) return 'TG';
  }
  const t = text.toLowerCase();
  if (/\bfe/.test(t)) return 'F';
  if (/\bma/.test(t)) return 'M';
  return null;
}

const FIELD_PATTERNS = [
  ['relation', /^\s*(?:Father|Husband|Mother|Others)(?:'?s)?(?:\s*Name)?\b/i],
  ['house', /^\s*House\s*Number\b/i],
  ['age_gender', /^\s*Ag[ea]\b/i],
  ['name', /^\s*Name\b/i],
];

/** Split a multi-line OCR block into fields by header label (port of parse_voter_block). */
export function parseVoterBlock(block) {
  const fields = { name: [], relation: [], house: [], age_gender: [] };
  let current = null;
  for (const raw of String(block || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const hit = FIELD_PATTERNS.find(([, re]) => re.test(line));
    if (hit) current = hit[0];
    if (current) fields[current].push(line);
  }
  return Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, v.join(' ')]));
}

const PREFIX_CORRECTIONS = {
  AZKA: 'AZK4', AZKO: 'AZK0', AZKI: 'AZK1', A2Z2K: 'AZK', A2ZK: 'AZK', AZ2K: 'AZK',
  CRJO: 'CRJ0', CRJI: 'CRJ1', CR2J: 'CRJ', C2RJ: 'CRJ', CRJ2: 'CRJ', CRU: 'CRJ',
  TS0: 'TSO', '1S0': 'TSO', '1SO': 'TSO', ORJ: 'CRJ', CRY: 'CRJ', ORU: 'CRJ', UR0: 'URO',
};
const DIGIT_FIX = { O: '0', Q: '0', D: '0', I: '1', l: '1', L: '1', Z: '2', A: '4', S: '5', G: '6', T: '7', B: '8' };
const LETTER_FIX = { 0: 'O', 1: 'I', 2: 'Z', 4: 'A', 5: 'S', 6: 'G', 7: 'T', 8: 'B' };

function levenshtein(a, b) {
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++)
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return dp[a.length][b.length];
}

function fixPrefix(prefix, knownPrefixes) {
  let p = prefix.toUpperCase();
  if (PREFIX_CORRECTIONS[p]) p = PREFIX_CORRECTIONS[p].slice(0, 3);
  p = [...p].map((c) => LETTER_FIX[c] || c).join('');
  if (knownPrefixes.length && !knownPrefixes.includes(p)) {
    // snap to the nearest known prefix if exactly one is 1 edit away (CRI -> CRJ)
    const near = knownPrefixes.filter((k) => levenshtein(k, p) === 1);
    if (near.length === 1) p = near[0];
  }
  return p;
}

/**
 * EPIC = 3 letters + 7 digits. Unlike the Python version (where the validated
 * value was computed but never written to the output), this result IS used.
 * Returns {epic, valid}. When not valid, epic is the best-effort cleaned text.
 */
export function validateAndFixEpic(raw, knownPrefixes = []) {
  const cleaned = String(raw || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
  if (!cleaned) return { epic: '', valid: false };
  // find the most plausible 10-char window (raw text may carry stray chars)
  if (cleaned.length < 3) return { epic: cleaned, valid: false };
  let best = null;
  const last = Math.max(0, cleaned.length - 10);
  for (let i = 0; i <= last; i++) {
    const win = cleaned.slice(i, i + 10);
    const prefix = fixPrefix(win.slice(0, 3), knownPrefixes);
    const num = [...win.slice(3)].map((c) => DIGIT_FIX[c] || c).join('').replace(/\D/g, '');
    const score = (/^[A-Z]{3}$/.test(prefix) ? 2 : 0) + (num.length === 7 ? 2 : 0)
      + (knownPrefixes.includes(prefix) ? 1 : 0);
    if (!best || score > best.score) best = { prefix, num, score };
  }
  const { prefix, num } = best;
  const epic = prefix + num.slice(0, 7);
  const valid = /^[A-Z]{3}\d{7}$/.test(epic);
  // Flagged-but-kept: an invalid EPIC is still saved (best-effort text) and marked in Flags.
  return { epic: valid ? epic : cleaned, valid };
}

/**
 * Raw box rows -> structured rows. Each raw row:
 * {number, ocr_number, top_right_text, line1..line4, page, box, file}
 */
/** Prefixes (3 letters) seen often enough in the OCR output to be trusted; used to snap near-misses. */
export function learnPrefixes(rawRows) {
  const counts = new Map();
  for (const r of rawRows) {
    const m = String(r.top_right_text || '').toUpperCase().replace(/[^A-Z0-9]/g, '').match(/([A-Z]{3})\d{7}/);
    if (m) counts.set(m[1], (counts.get(m[1]) || 0) + 1);
  }
  const min = Math.max(3, Math.ceil(rawRows.length * 0.02));
  return [...counts].filter(([, n]) => n >= min).sort((a, b) => b[1] - a[1]).map(([p]) => p);
}

export function processRawData(rawRows, { knownPrefixes } = {}) {
  knownPrefixes ??= learnPrefixes(rawRows);
  const rows = rawRows
    .filter((r) => ['number', 'top_right_text', 'full_text', 'line1', 'line2', 'line3', 'line4']
      .some((k) => r[k] !== undefined && r[k] !== null && String(r[k]).trim() !== ''))
    .map((r) => {
      const block = r.full_text ?? [r.line1, r.line2, r.line3, r.line4].filter(Boolean).join('\n');
      const f = parseVoterBlock(block);
      const [relName, relType] = extractNameAndRelation(f.relation);
      const { epic, valid } = validateAndFixEpic(r.top_right_text, knownPrefixes);
      const out = {
        'Part S.No': cleanNumber(r.number),
        'Voter Full Name': extractAndFormatName(f.name),
        "Relative's Name": relName,
        'Relation Type': relType,
        Age: extractAge(f.age_gender) ?? extractAge(block),
        Gender: extractGender(f.age_gender) ?? extractGender(block),
        'House No': extractHouseNumber(f.house),
        'EPIC No': epic,
        Page: r.page,
        Box: r.box,
        File: r.file || '',
      };
      const flags = [];
      if (!valid) flags.push('EPIC');
      if (!out['Voter Full Name']) flags.push('NAME');
      if (out.Age === null || out.Age < 18 || out.Age > 120) flags.push('AGE');
      if (!out.Gender) flags.push('GENDER');
      if (!relType) flags.push('RELATION');
      out.Flags = flags.join(' ');
      return out;
    });
  rows.sort((a, b) => (a.File > b.File ? 1 : a.File < b.File ? -1 : 0)
    || (a['Part S.No'] ?? Infinity) - (b['Part S.No'] ?? Infinity));
  return rows;
}

/** RFC 4180 CSV with UTF-8 BOM so Excel opens it correctly. */
export function toCSV(rows, columns) {
  const esc = (v) => {
    if (v === null || v === undefined) return '';
    const s = String(v);
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [columns.map(esc).join(',')];
  for (const r of rows) lines.push(columns.map((c) => esc(r[c])).join(','));
  return '﻿' + lines.join('\r\n') + '\r\n';
}
