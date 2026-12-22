/**
 * Catalog helpers for the material card. Pure functions over catalog entries
 * ({id, engine, config, label, scripts, languages, kind, crop, note, loadable}).
 */

export const KINDS = ['handwritten', 'printed', 'both'];
const DEFAULT_MATERIAL = { script: 'unknown', kind: 'handwritten', language: 'any' };

const _loadable = models => (models || []).filter(e => e.loadable !== false);

/** Scripts of loadable entries ("*" excluded), sorted, "unknown" last. */
export function scriptOptions(models) {
    const s = new Set();
    for (const e of _loadable(models)) for (const sc of e.scripts || []) if (sc !== '*') s.add(sc);
    return [...[...s].sort(), 'unknown'];
}

/** "any" first, then languages of loadable entries of this script, sorted. */
export function languageOptions(models, script) {
    const s = new Set();
    if (script !== 'unknown') {
        for (const e of _loadable(models)) {
            if (!(e.scripts || []).includes(script)) continue;
            for (const l of e.languages || []) s.add(l);
        }
    }
    return ['any', ...[...s].sort()];
}

/** Engine equal, every entry.config key equal (as string), crop absent/auto/equal. */
export function matchesEntry(engineName, config, entry) {
    if (!entry || engineName !== entry.engine) return false;
    const cfg = config || {};
    for (const [k, v] of Object.entries(entry.config || {})) {
        if (cfg[k] === undefined || String(cfg[k]) !== String(v)) return false;
    }
    const crop = cfg.line_crop;
    return crop === undefined || crop === '' || crop === 'auto' || crop === entry.crop;
}

/** First entry matching engine and config, line_crop ignored. */
export function findCatalogEntry(models, engineName, config) {
    const cfg = { ...(config || {}) };
    delete cfg.line_crop;
    return (models || []).find(e => matchesEntry(engineName, cfg, e)) || null;
}

/** Saved material choice, every value outside the current options replaced by its default. */
export function normaliseMaterial(saved, models) {
    const s = saved && typeof saved === 'object' ? saved : {};
    const script = scriptOptions(models).includes(s.script) ? s.script : DEFAULT_MATERIAL.script;
    const kind = KINDS.includes(s.kind) ? s.kind : DEFAULT_MATERIAL.kind;
    const language = languageOptions(models, script).includes(s.language) ? s.language : DEFAULT_MATERIAL.language;
    return { script, kind, language };
}
