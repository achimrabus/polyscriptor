// Pure catalog helpers of the material card (no DOM).
//
//   node web/tests/test_catalog_utils.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const STATIC = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'static');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'polyscriptor-utils-'));
fs.copyFileSync(path.join(STATIC, 'components', 'catalog-utils.js'), path.join(tmp, 'catalog-utils.js'));
fs.writeFileSync(path.join(tmp, 'package.json'), '{"type":"module"}');
const U = await import(pathToFileURL(path.join(tmp, 'catalog-utils.js')).href);

const CRNN = 'CRNN-CTC (PyLaia-inspired)';
const ukr = { id: 'ukr', engine: CRNN, config: { model_path: 'Ukrainian (4.76% CER)' }, scripts: ['Cyrillic'],
              languages: ['Ukrainian'], kind: 'handwritten', crop: 'polygon', loadable: true };
const glag = { id: 'glag', engine: 'TrOCR', config: { model_path: 'x/glag' }, scripts: ['Glagolitic'],
               languages: [], kind: 'handwritten', crop: 'bbox', loadable: true };
const gone = { id: 'gone', engine: 'TrOCR', config: { model_path: 'x/ru' }, scripts: ['Cyrillic'],
               languages: ['Russian'], kind: 'handwritten', crop: 'bbox', loadable: false };
const gen = { id: 'gen', engine: 'Chandra', config: {}, scripts: ['*'], languages: [], kind: 'both', crop: 'bbox' };
const m = [ukr, glag, gone, gen];

let n = 0;
const t = (name, fn) => { fn(); n++; console.log('ok   ' + name); };

t('scriptOptions', () => assert.deepEqual(U.scriptOptions(m), ['Cyrillic', 'Glagolitic', 'unknown']));
t('languageOptions skips unloadable', () => assert.deepEqual(U.languageOptions(m, 'Cyrillic'), ['any', 'Ukrainian']));
t('languageOptions unknown', () => assert.deepEqual(U.languageOptions(m, 'unknown'), ['any']));
t('matchesEntry crop', () => {
    assert.equal(U.matchesEntry(CRNN, { model_path: 'Ukrainian (4.76% CER)', line_crop: 'polygon' }, ukr), true);
    assert.equal(U.matchesEntry(CRNN, { model_path: 'Ukrainian (4.76% CER)', line_crop: 'bbox' }, ukr), false);
    assert.equal(U.matchesEntry(CRNN, { model_path: 'Ukrainian (4.76% CER)', line_crop: 'auto' }, ukr), true);
    assert.equal(U.matchesEntry('TrOCR', { model_path: 'Ukrainian (4.76% CER)' }, ukr), false);
});
t('matchesEntry empty config', () => assert.equal(U.matchesEntry('Chandra', { prompt_mode: 'ocr' }, gen), true));
t('findCatalogEntry', () => {
    assert.equal(U.findCatalogEntry(m, CRNN, { model_path: '/my/model.pt' }), null);
    assert.equal(U.findCatalogEntry(m, CRNN, { model_path: 'Ukrainian (4.76% CER)', line_crop: 'bbox' }).id, 'ukr');
});
t('normaliseMaterial', () => {
    assert.deepEqual(U.normaliseMaterial({ script: 'Cyrillic', kind: 'printed', language: 'Klingon' }, m),
                     { script: 'Cyrillic', kind: 'printed', language: 'any' });
    assert.deepEqual(U.normaliseMaterial(null, m), { script: 'unknown', kind: 'handwritten', language: 'any' });
    assert.equal(U.normaliseMaterial({ script: 'Runic' }, m).script, 'unknown');
    assert.equal(U.normaliseMaterial({ kind: 'carved' }, m).kind, 'handwritten');
});

fs.rmSync(tmp, { recursive: true, force: true });
console.log(`ok (${n} tests)`);
