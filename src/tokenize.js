// tokenize.js — deterministic tokenizer shared by BM25 and the hash embedder.
//
// Scope (documented in SPEC §4.1): case folding, NFC normalization, Unicode
// letter/number runs (ASCII plus accented Latin, Cyrillic, Greek, Arabic,
// Hebrew, Devanagari, ...), CJK-range codepoints as unigrams, drop short
// tokens (unless numeric), English stopword list. No stemming — deferred
// to v1, and honestly labeled.

export const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by', 'can', 'did',
  'do', 'does', 'for', 'from', 'had', 'has', 'have', 'how', 'i', 'if', 'in',
  'into', 'is', 'it', 'its', 'me', 'my', 'no', 'not', 'of', 'on', 'or', 'our',
  'out', 'she', 'so', 'that', 'the', 'their', 'them', 'then', 'there', 'these',
  'they', 'this', 'to', 'too', 'up', 'us', 'was', 'we', 'were', 'what', 'when',
  'which', 'who', 'why', 'will', 'with', 'you', 'your',
]);

// `u` flag matters: without it the class matches UTF-16 code UNITS, and the
// high surrogate of astral characters (emoji etc., U+1F525 = D83D DD25) fell
// inside the last range — emoji became "CJK" unigram tokens.
const CJK = /[㐀-䶿一-鿿豈-﫿぀-ヿ]/u;
// Any Unicode letter, number, or combining mark continues a run, plus
// underscore (identifiers) and ZWJ/ZWNJ (joiners inside Persian/Arabic words).
// Everything else — whitespace, punctuation, emoji, symbols — separates.
// Before this, runs were [a-z0-9_] only: accented words truncated at the
// accent ("café" -> "caf") and Cyrillic/Greek/Arabic/Hebrew text produced
// no tokens at all, silently indexing as empty documents.
const RUN_CHAR = /[\p{L}\p{N}\p{M}_\u200C\u200D]/u;
const NUMERIC = /^[\p{N}]+$/u;

// Returns an array of tokens in source order. Deterministic for a given input.
export function tokenize(text, { stop = true } = {}) {
  // NFC first: composed ("é" U+00E9) and decomposed ("e" + U+0301) spellings
  // of the same word must tokenize identically.
  const src = String(text ?? '').normalize('NFC').toLowerCase();
  const out = [];
  let run = '';
  const flush = () => {
    if (run === '') return;
    const tok = run;
    run = '';
    const numeric = NUMERIC.test(tok);
    if ([...tok].length < 2 && !numeric) return;
    if (stop && STOPWORDS.has(tok)) return;
    out.push(tok);
  };
  for (const ch of src) {
    // CJK (incl. Hangul syllables, covered by the wide third range): one
    // token per character (unigrams). Honest v0 limitation — no
    // segmentation, no n-grams — but deterministic and better than dropping.
    if (CJK.test(ch)) {
      flush();
      out.push(ch);
      continue;
    }
    if (RUN_CHAR.test(ch)) {
      run += ch;
      continue;
    }
    flush();
  }
  flush();
  return out;
}

export function termFreq(tokens) {
  const tf = new Map();
  for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);
  return tf;
}
