// Usage: node scripts/test_browser.mjs <roll.pdf> <truth.csv>
const log = (...a) => fs.writeSync(1, a.map((x) => typeof x === 'string' ? x : JSON.stringify(x, null, 1)).join(' ') + '\n');
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [pdf, truthPath] = process.argv.slice(2);
const root = path.resolve('docs');
const mime = { '.html':'text/html', '.js':'text/javascript', '.mjs':'text/javascript', '.wasm':'application/wasm', '.gz':'application/gzip' };
const srv = http.createServer((q, s) => {
  const p = path.join(root, decodeURIComponent(q.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!p.startsWith(root) || !fs.existsSync(p)) { s.writeHead(404); return s.end(); }
  s.writeHead(200, { 'content-type': mime[path.extname(p)] || 'application/octet-stream' }); fs.createReadStream(p).pipe(s);
}).listen(0);
const url = `http://localhost:${srv.address().port}/`;
const b = await chromium.launch(); const pg = await b.newPage();
pg.on('console', (m) => { if (['error','warning'].includes(m.type())) log('[page]', m.text()); });
pg.on('pageerror', (e) => log('[pageerror]', e.message));
log('goto',url);await pg.goto(url);log('loaded');
log('setting files');await pg.setInputFiles('#file', pdf);log('files set');
const t0 = Date.now();
log('clicking');await pg.click('#run',{timeout:15000});log('clicked');
const poll=setInterval(async()=>{try{log(((Date.now()-t0)/1000|0)+'s', await pg.textContent('#status'))}catch{}},10000);
await pg.waitForFunction(() => !document.getElementById('result').hidden || document.getElementById('err').textContent, null, { timeout: 280000 });
log('err:', await pg.textContent('#err'), '| secs', (Date.now() - t0) / 1000);
const rows = await pg.evaluate(() => window.__erx.getRows());
const csvLines = fs.readFileSync(truthPath, 'utf8').trim().split(/\r?\n/).slice(1).map((l) => l.split(','));
const T = new Map(csvLines.map(([sno, epic, name, rel, reltype, house, age, g]) => [+sno, { epic, name, rel, reltype, house, age, g }]));
const acc = { epic:0, name:0, rel:0, reltype:0, house:0, age:0, gender:0, sno:0 }; let n = 0;
for (const r of rows) { const t = T.get(r['Part S.No']); if (!t) continue; n++;
  acc.epic += r['EPIC No'] === t.epic; acc.name += r['Voter Full Name'].toUpperCase() === t.name.toUpperCase();
  acc.rel += r["Relative's Name"].toUpperCase() === t.rel.toUpperCase(); acc.reltype += r['Relation Type'] === t.reltype;
  acc.house += r['House No'].toUpperCase() === t.house.toUpperCase(); acc.age += String(r.Age) === t.age; acc.gender += r.Gender === t.g; }
log('rows', rows.length, 'matched by S.No', n); for (const k in acc) log(k, (acc[k] / Math.max(n,1)).toFixed(3));
log(rows.filter((r)=>r['EPIC No']!==T.get(r['Part S.No']).epic).slice(0,12).map((r)=>r['EPIC No']+' vs '+T.get(r['Part S.No']).epic));
await b.close(); srv.close();
