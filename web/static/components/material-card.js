/**
 * Material card: script, type and language in, a curated suggestion with up to
 * two alternatives out. "Use" fills the engine details below and loads the model.
 */

import { api, on } from '../app.js';
import { applyCatalogEntry, setCatalog, currentSelection } from './engine-panel.js';
import { scriptOptions, languageOptions, matchesEntry, normaliseMaterial } from './catalog-utils.js';

const $ = id => document.getElementById(id);
const LS_MATERIAL = 'polyscriptor_material';
const ERROR_TEXT = 'Suggestions unavailable; choose a model below.';
const KIND_LABELS = { handwritten: 'Handwriting', printed: 'Print', both: 'Mixed / not sure' };

let _models = [];
let _suggestions = [];   // [shown, ...alternatives]
let _applied = null;     // entry last applied with Use
let _requestNo = 0;

function _fill(select, values, labelOf, current) {
    select.innerHTML = '';
    for (const v of values) {
        const opt = document.createElement('option');
        opt.value = v;
        opt.textContent = labelOf(v);
        select.appendChild(opt);
    }
    select.value = values.includes(current) ? current : values[0];
}

const _scriptLabel = v => (v === 'unknown' ? 'Unknown / other' : v);
const _langLabel = v => (v === 'any' ? 'Any' : v);

function _material() {
    return { script: $('mat-script').value, kind: $('mat-kind').value, language: $('mat-language').value };
}

function _save() {
    try { localStorage.setItem(LS_MATERIAL, JSON.stringify(_material())); } catch (_) { /* storage blocked */ }
}

function _loadSaved() {
    try { return JSON.parse(localStorage.getItem(LS_MATERIAL) || 'null'); } catch (_) { return null; }
}

function _showError() {
    _suggestions = [];
    $('mat-message').textContent = ERROR_TEXT;
    $('mat-result').classList.add('hidden');
    $('mat-use').classList.add('hidden');
}

function _render() {
    const [shown, ...alts] = _suggestions;
    if (!shown) { _showError(); return; }
    $('mat-message').textContent = '';
    $('mat-result').classList.remove('hidden');
    $('mat-use').classList.remove('hidden');
    $('mat-suggestion').textContent = `Suggested: ${shown.engine} · ${shown.label || shown.id}`;
    $('mat-note').textContent = shown.note || '';
    const box = $('mat-alternatives');
    box.innerHTML = '';
    if (alts.length) {
        box.appendChild(document.createTextNode('Alternatives: '));
        alts.forEach((alt, i) => {
            if (i) box.appendChild(document.createTextNode(' · '));
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'link-btn';
            b.dataset.id = alt.id;
            b.textContent = alt.label || alt.id;
            b.title = `${alt.engine}${alt.note ? ' — ' + alt.note : ''}`;
            b.addEventListener('click', () => {
                _suggestions = [alt, ..._suggestions.filter(e => e !== alt)];
                _render();
                _updateStatus();
            });
            box.appendChild(b);
        });
    }
}

function _updateStatus() {
    const status = $('mat-status');
    if (!status) return;
    // the status belongs to the applied entry; another suggestion on show gets none
    if (!_applied || _suggestions[0]?.id !== _applied.id) { status.textContent = ''; return; }
    const { engine, config } = currentSelection();
    status.textContent = matchesEntry(engine, config, _applied) ? 'In use' : 'Custom selection';
}

async function _recommend() {
    const m = _material();
    const body = { script: m.script, kind: m.kind };
    if (m.language !== 'any') body.language = m.language;
    const no = ++_requestNo;
    try {
        const resp = await api('/api/recommend', { method: 'POST', body: JSON.stringify(body) });
        const data = await resp.json();
        if (no !== _requestNo) return;   // a newer request is on its way
        _suggestions = data.suggestions || [];
        _render();
        _updateStatus();
    } catch (_) {
        if (no === _requestNo) _showError();
    }
}

function _onMaterialChange(ev) {
    if (ev?.target?.id === 'mat-script') {
        _fill($('mat-language'), languageOptions(_models, $('mat-script').value), _langLabel, $('mat-language').value);
    }
    _save();
    _recommend();
}

async function _onUse() {
    const entry = _suggestions[0];
    if (!entry) return;
    const btn = $('mat-use');
    btn.disabled = true;
    try {
        const res = await applyCatalogEntry(entry);
        if (res.loaded) _applied = entry;
        _updateStatus();
    } finally {
        btn.disabled = false;
    }
}

export async function initMaterialCard() {
    if (!$('material-card')) return;
    _fill($('mat-kind'), Object.keys(KIND_LABELS), v => KIND_LABELS[v], 'handwritten');
    $('mat-use').addEventListener('click', _onUse);
    for (const id of ['mat-script', 'mat-kind', 'mat-language']) {
        $(id).addEventListener('change', _onMaterialChange);
    }
    on('engine-config-changed', _updateStatus);

    try {
        const resp = await api('/api/catalog');
        _models = (await resp.json()).models || [];
    } catch (_) {
        _models = [];
        _fill($('mat-script'), ['unknown'], _scriptLabel, 'unknown');
        _fill($('mat-language'), ['any'], _langLabel, 'any');
        _showError();
        return;
    }
    setCatalog(_models);
    const m = normaliseMaterial(_loadSaved(), _models);
    _fill($('mat-script'), scriptOptions(_models), _scriptLabel, m.script);
    _fill($('mat-kind'), Object.keys(KIND_LABELS), v => KIND_LABELS[v], m.kind);
    _fill($('mat-language'), languageOptions(_models, m.script), _langLabel, m.language);
    await _recommend();
}
