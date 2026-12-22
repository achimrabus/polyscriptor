// jsdom run of the engine panel entry points and the material card (model selection phase 2).
//
//   NODE_PATH=<dir with jsdom 22> node web/tests/test_material_card.mjs
//
// Static files are copied to a temp dir with {"type":"module"}; fetch is a stub, no server.
// Each scenario builds a fresh DOM and loads the modules from its own copy.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
const { JSDOM } = require('jsdom');

const STATIC = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'static');
const tmps = [];
function freshCopy() {   // one copy per scenario: fresh module instances, no shared event bus
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'polyscriptor-card-'));
    fs.cpSync(STATIC, tmp, { recursive: true });
    fs.writeFileSync(path.join(tmp, 'package.json'), '{"type":"module"}');
    tmps.push(tmp);
    return tmp;
}

const CRNN = 'CRNN-CTC (PyLaia-inspired)';
const UKR = 'Ukrainian (4.76% CER)';
const CS = 'Church Slavonic (2.89% CER)';
export const ENTRIES = {
    ukr: { id: 'ukr', engine: CRNN, config: { model_path: UKR }, label: 'Ukrainian handwriting', scripts: ['Cyrillic'],
           languages: ['Ukrainian'], kind: 'handwritten', crop: 'polygon', note: 'CER 5.1 %', loadable: true },
    cs: { id: 'cs', engine: CRNN, config: { model_path: CS }, label: 'Church Slavonic manuscripts', scripts: ['Cyrillic'],
          languages: ['Church Slavonic'], kind: 'handwritten', crop: 'bbox', note: 'CER 2.9 %', loadable: true },
    glag: { id: 'glag', engine: 'TrOCR', config: { model_path: 'x/glag' }, label: 'Glagolitic', scripts: ['Glagolitic'],
            languages: [], kind: 'handwritten', crop: 'bbox', note: '', loadable: true },
    gen: { id: 'gen', engine: 'Chandra', config: {}, label: 'General page OCR', scripts: ['*'], languages: [],
           kind: 'both', crop: 'bbox', note: 'slow', loadable: true },
    gem: { id: 'gem', engine: 'Commercial APIs', config: { provider: 'Gemini' }, label: 'Gemini', scripts: ['*'],
           languages: [], kind: 'both', crop: 'bbox', note: 'needs API key', loadable: true },
    missing: { id: 'missing', engine: CRNN, config: { model_path: 'Missing' }, label: 'gone', scripts: ['Cyrillic'],
               languages: [], kind: 'handwritten', crop: 'bbox', note: '', loadable: true },
};

const LINE_CROP = { key: 'line_crop', type: 'select', label: 'Line crop', default: 'auto',
                    options: ['auto', 'bbox', 'polygon'].map(v => ({ label: v, value: v })) };
const SCHEMAS = {
    [CRNN]: { fields: [{ key: 'model_path', type: 'select', label: 'Model',
                         options: [UKR, CS].map(v => ({ label: v, value: v })) }, LINE_CROP] },
    TrOCR: { fields: [{ key: 'model_path', type: 'select', label: 'Model',
                        options: [{ label: 'glag', value: 'x/glag' }] }, LINE_CROP] },
    Chandra: { fields: [LINE_CROP] },
    'Commercial APIs': { fields: [
        { key: 'provider', type: 'select', label: 'Provider', options: ['OpenAI', 'Gemini'].map(v => ({ label: v, value: v })) },
        { key: 'model', type: 'select', label: 'Model', options: [], dynamic: true }, LINE_CROP] },
};

export async function boot({ storage = {}, recommend = null, catalogFails = false, delays = {} } = {}) {
    const dom = new JSDOM(fs.readFileSync(path.join(STATIC, 'index.html'), 'utf8'),
                          { url: 'http://localhost/', pretendToBeVisual: true });
    const w = dom.window;
    for (const [k, v] of Object.entries(storage)) w.localStorage.setItem(k, v);
    for (const k of ['window', 'document', 'localStorage', 'CustomEvent', 'Event', 'EventTarget', 'HTMLElement',
                     'Node', 'FormData', 'Blob', 'File', 'getComputedStyle', 'requestAnimationFrame',
                     'matchMedia', 'navigator']) {
        try { globalThis[k] = k === 'window' ? w : w[k]; } catch (e) { /* read-only in Node */ }
    }
    w.matchMedia = w.matchMedia || (() => ({ matches: false, addEventListener() {}, addListener() {} }));
    globalThis.matchMedia = w.matchMedia;
    w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, { get: () => () => {} });

    const calls = { load: [], recommend: [], active: 0, maxActive: 0 };
    const sleep = ms => new Promise(r => setTimeout(r, ms || 0));
    globalThis.fetch = w.fetch = async (url, opts = {}) => {
        const json = (body, status = 200) => ({ ok: status < 400, status, statusText: 'x',
                                                json: async () => body, text: async () => '' });
        if (url === '/api/engines') {
            return json(Object.keys(SCHEMAS).map(name => ({ name, available: true, description: '' })));
        }
        const m = url.match(/^\/api\/engine\/(.+)\/config-schema$/);
        if (m) { await sleep(delays.schema); return json(SCHEMAS[decodeURIComponent(m[1])] || { fields: [] }); }
        if (url === '/api/engine/load') {
            const body = JSON.parse(opts.body);
            calls.load.push(body);
            calls.active++; calls.maxActive = Math.max(calls.maxActive, calls.active);
            await sleep(delays.load);
            calls.active--;
            return json({ engine_name: body.engine_name, pool_key: 'k', load_time_s: 0 });
        }
        if (url === '/api/catalog') {
            return catalogFails ? json({ detail: 'down' }, 500) : json({ models: Object.values(ENTRIES) });
        }
        if (url === '/api/recommend') {
            const body = JSON.parse(opts.body);
            calls.recommend.push(body);
            if (recommend) return recommend(body, json);
            const ids = body.script === 'Cyrillic' ? ['ukr', 'cs', 'gen'] : ['gen'];
            return json({ suggestions: ids.map(i => ENTRIES[i]) });
        }
        return json({});
    };

    const tmp = freshCopy();
    const app = await import(pathToFileURL(path.join(tmp, 'app.js')).href);
    const panel = await import(pathToFileURL(path.join(tmp, 'components', 'engine-panel.js')).href);
    w.document.dispatchEvent(new w.Event('DOMContentLoaded'));
    await flush();
    return { w, app, panel, calls, $: id => w.document.getElementById(id) };
}

export const flush = (ms = 60) => new Promise(r => setTimeout(r, ms));

let fehler = 0;
export const check = (ok, msg) => { console.log((ok ? 'ok   ' : 'FAIL ') + msg); if (!ok) fehler++; };

function change(w, el, value) {
    el.value = value;
    el.dispatchEvent(new w.Event('change', { bubbles: true }));
}

// ── Task 2: engine panel entry points ───────────────────────────────────

async function apply_loads_once_with_entry_values() {
    const { panel, calls } = await boot({ storage: {
        polyscriptor_last_engine: 'TrOCR',
        [`polyscriptor_config_${CRNN}`]: JSON.stringify({ model_path: CS }) } });
    calls.load.length = 0;
    const res = await panel.applyCatalogEntry(ENTRIES.ukr);
    await flush();
    check(calls.load.length === 1, `apply loads exactly once (${calls.load.length})`);
    const cfg = (calls.load[0] || {}).config || {};
    check(res.loaded === true && cfg.model_path === UKR && cfg.line_crop === 'auto',
          `apply loads the entry's model and crop (${JSON.stringify(cfg)})`);
}

async function apply_unknown_option_does_not_load() {
    const { panel, calls, $ } = await boot();
    calls.load.length = 0;
    const res = await panel.applyCatalogEntry(ENTRIES.missing);
    check(res.loaded === false && res.reason === 'option' && calls.load.length === 0,
          `unknown option: no load (${JSON.stringify(res)}, ${calls.load.length} loads)`);
    check($('toast-container').textContent.includes('not available'), 'unknown option: toast says not available');
}

async function apply_dynamic_engine_opens_details() {
    const { panel, calls, $ } = await boot();
    calls.load.length = 0;
    const res = await panel.applyCatalogEntry(ENTRIES.gem);
    check(res.reason === 'dynamic' && calls.load.length === 0, `dynamic engine: not loaded (${JSON.stringify(res)})`);
    check($('cfg-provider').value === 'Gemini' && $('engine-details').open === true,
          'dynamic engine: provider set, details open');
}

async function hint_marks_uncatalogued_model() {
    const { w, panel, $ } = await boot({ storage: { polyscriptor_last_engine: CRNN } });
    panel.setCatalog([ENTRIES.ukr]);
    change(w, $('cfg-model_path'), CS);
    check($('catalog-hint').textContent === 'not in catalog', `hint on uncatalogued model ("${$('catalog-hint').textContent}")`);
    change(w, $('cfg-model_path'), UKR);
    check($('catalog-hint').textContent === '', 'no hint on a catalogued model');
}

async function details_default_open_for_returning_user() {
    let { $ } = await boot({ storage: { polyscriptor_last_engine: CRNN } });
    check($('engine-details').open === true, 'details open for a returning user');
    ({ $ } = await boot({ storage: { polyscriptor_last_engine: CRNN, polyscriptor_engine_details_open: '0' } }));
    check($('engine-details').open === false, 'details closed when stored closed');
    ({ $ } = await boot());
    check($('engine-details').open === false, 'details closed for a first visit');
}

async function all_engine_ids_still_present() {
    const { $ } = await boot();
    const ids = ['engine-select', 'config-form', 'btn-load-model', 'engine-status', 'kraken-preset-select'];
    check(ids.every(id => $(id)), 'all engine ids still present');
    check(!$('engine-details').contains($('engine-status')), 'engine status stays visible outside the details');
}

async function apply_during_slow_schema_loads_entry_last() {
    const saved = { polyscriptor_last_engine: CRNN, [`polyscriptor_config_${CRNN}`]: JSON.stringify({ model_path: CS }) };
    const { w, panel, calls, $ } = await new Promise(async resolve => {
        // apply while the startup schema request is still pending
        const p = boot({ storage: saved, delays: { schema: 150 } });
        resolve(await p);
    });
    // boot() waited only 60 ms, the startup schema (150 ms) may still be running
    const res = await panel.applyCatalogEntry(ENTRIES.ukr);
    await flush(400);
    const fields = $('config-form').querySelectorAll('[data-key="model_path"]').length;
    const last = (calls.load.at(-1) || {}).config || {};
    check(fields === 1, `one model field after racing selects (${fields})`);
    check(res.loaded === true && last.model_path === UKR, `last load is the entry (${calls.load.map(c => c.config.model_path)})`);
    check($('cfg-model_path').value === UKR, 'form shows the entry');
}

async function apply_waits_for_running_autoload() {
    const saved = { polyscriptor_last_engine: CRNN, [`polyscriptor_config_${CRNN}`]: JSON.stringify({ model_path: CS }) };
    const { panel, calls } = await boot({ storage: saved, delays: { load: 300 } });
    const res = await panel.applyCatalogEntry(ENTRIES.ukr);
    await flush(100);
    check(calls.maxActive === 1, `loads never overlap (max ${calls.maxActive} at once)`);
    check(res.loaded === true && (calls.load.at(-1) || {}).config?.model_path === UKR,
          `entry loaded after the running auto-load (${calls.load.map(c => c.config.model_path)})`);
}

async function failed_apply_keeps_current_engine() {
    const { panel, calls, $ } = await boot({ storage: { polyscriptor_last_engine: 'TrOCR' } });
    calls.load.length = 0;
    const res = await panel.applyCatalogEntry(ENTRIES.missing);
    check(res.reason === 'option' && $('engine-select').value === 'TrOCR' && $('cfg-model_path').value === 'x/glag',
          `failed apply leaves TrOCR form untouched (${$('engine-select').value})`);
    check($('engine-details').open === true, 'failed apply opens the details');
}

export const TASK2 = [apply_during_slow_schema_loads_entry_last, apply_waits_for_running_autoload,
                      failed_apply_keeps_current_engine, apply_loads_once_with_entry_values, apply_unknown_option_does_not_load,
                      apply_dynamic_engine_opens_details, hint_marks_uncatalogued_model,
                      details_default_open_for_returning_user, all_engine_ids_still_present];

// ── Task 3: material card ───────────────────────────────────────────────

const card = $ => $('material-card');

async function card_defaults_unknown_and_suggests_generic() {
    const { $, calls } = await boot();
    check($('mat-script').value === 'unknown' && $('mat-kind').value === 'handwritten',
          `card defaults: unknown + handwritten (${$('mat-script').value}, ${$('mat-kind').value})`);
    const last = calls.recommend.at(-1) || {};
    check(last.script === 'unknown' && last.kind === 'handwritten' && !('language' in last),
          `first recommend asks without language (${JSON.stringify(last)})`);
    check($('mat-suggestion').textContent.includes('Chandra'), `generic suggestion shown ("${$('mat-suggestion').textContent}")`);
}

async function card_restores_and_sanitises_material() {
    const { $, calls } = await boot({ storage: {
        polyscriptor_material: JSON.stringify({ script: 'Cyrillic', kind: 'handwritten', language: 'Klingon' }) } });
    check($('mat-script').value === 'Cyrillic' && $('mat-language').value === 'any',
          `stale language falls back to any (${$('mat-language').value})`);
    check(!('language' in (calls.recommend.at(-1) || {})), 'no unknown language sent');
}

async function use_applies_and_reports_custom() {
    const { w, $, calls } = await boot();
    change(w, $('mat-script'), 'Cyrillic'); await flush();
    check($('mat-suggestion').textContent.includes('Ukrainian handwriting'), 'Cyrillic suggests the Ukrainian model');
    check($('mat-alternatives').querySelectorAll('button').length === 2, 'two alternatives');
    check($('mat-status').textContent === '', 'no status before Use');
    calls.load.length = 0;
    $('mat-use').click(); await flush(120);
    check(calls.load.length === 1 && calls.load[0].config.model_path === UKR, `Use loads Ukrainian (${calls.load.length})`);
    check($('mat-status').textContent === 'In use', `status In use ("${$('mat-status').textContent}")`);
    $('mat-alternatives').querySelector('button').click(); await flush();
    check($('mat-status').textContent === '', `status cleared when another suggestion is shown ("${$('mat-status').textContent}")`);
    $('mat-alternatives').querySelector('button').click(); await flush();   // back to ukr
    check($('mat-status').textContent === 'In use', 'status back when the applied entry is shown again');
    change(w, $('cfg-model_path'), CS); await flush();
    check($('mat-status').textContent === 'Custom selection', `status Custom selection ("${$('mat-status').textContent}")`);
    const saved = JSON.parse(w.localStorage.getItem('polyscriptor_material') || '{}');
    check(saved.script === 'Cyrillic', 'material choice saved');
}

async function alternative_becomes_suggestion() {
    const { w, $, calls } = await boot();
    change(w, $('mat-script'), 'Cyrillic'); await flush();
    $('mat-alternatives').querySelector('button').click(); await flush();
    check($('mat-suggestion').textContent.includes('Church Slavonic manuscripts'), 'first alternative becomes the suggestion');
    calls.load.length = 0;
    $('mat-use').click(); await flush(120);
    check(calls.load.length === 1 && calls.load[0].config.model_path === CS, 'Use loads the alternative');
}

async function language_list_follows_script() {
    const { w, $ } = await boot();
    change(w, $('mat-script'), 'Cyrillic'); await flush();
    const langs = [...$('mat-language').options].map(o => o.value);
    check(langs.join() === 'any,Church Slavonic,Ukrainian', `Cyrillic languages (${langs.join()})`);
    change(w, $('mat-language'), 'Ukrainian'); await flush();
    change(w, $('mat-script'), 'Glagolitic'); await flush();
    check($('mat-language').value === 'any', 'language resets when the script does not offer it');
}

async function recommend_failure_keeps_details_usable() {
    const { $ } = await boot({ recommend: (_b, json) => json({ detail: 'boom' }, 500) });
    check($('mat-message').textContent === 'Suggestions unavailable; choose a model below.',
          `error message ("${$('mat-message').textContent}")`);
    check($('mat-use').classList.contains('hidden') && !$('engine-select').disabled, 'Use hidden, engine select usable');
}

async function catalog_failure_keeps_details_usable() {
    const { $ } = await boot({ catalogFails: true });
    check($('mat-message').textContent === 'Suggestions unavailable; choose a model below.', 'catalog failure message');
    check(!$('engine-select').disabled, 'engine select usable');
}

async function curated_disclaimer_shown() {
    const { $ } = await boot();
    check(card($).textContent.includes('curated list'), 'disclaimer: curated list');
}

const TASK3 = [card_defaults_unknown_and_suggests_generic, card_restores_and_sanitises_material,
               use_applies_and_reports_custom, alternative_becomes_suggestion, language_list_follows_script,
               recommend_failure_keeps_details_usable, catalog_failure_keeps_details_usable,
               curated_disclaimer_shown];

for (const fn of [...TASK2, ...TASK3]) {
    try { await fn(); } catch (e) { check(false, `${fn.name} threw: ${e.message}`); }
}
console.log(fehler ? `${fehler} FAILED` : 'all passed');
for (const t of tmps) fs.rmSync(t, { recursive: true, force: true });
process.exit(fehler ? 1 : 0);
