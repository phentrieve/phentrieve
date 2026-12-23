import {
  disagreeingReports,
  normalizeFindingStatus,
  normalizeTemporality,
  selectReport,
} from '../utils/assertion';

export function summarizeDocumentQuery(query) {
  if (typeof query !== 'string') {
    return '';
  }

  const compact = query.replace(/\s+/g, ' ').trim();
  if (compact.length <= 120) {
    return compact;
  }

  return `${compact.slice(0, 117)}...`;
}

export function countDocumentWords(query) {
  if (typeof query !== 'string') {
    return 0;
  }

  return query.trim().split(/\s+/).filter(Boolean).length;
}

export function resolveChunkOffsetsInNote(noteText, chunks) {
  const offsets = new Map();
  let searchFrom = 0;

  chunks.forEach((chunk) => {
    const chunkText =
      typeof chunk?.text === 'string'
        ? chunk.text
        : typeof chunk?.chunk_text === 'string'
          ? chunk.chunk_text
          : '';

    if (!chunkText || chunk?.chunk_id == null) {
      return;
    }

    let offset = noteText.indexOf(chunkText, searchFrom);
    if (offset === -1) {
      offset = noteText.indexOf(chunkText);
    }
    if (offset === -1) {
      return;
    }

    offsets.set(chunk.chunk_id, offset);
    offsets.set(String(chunk.chunk_id), offset);
    searchFrom = Math.max(offset + 1, searchFrom);
  });

  return offsets;
}

/** Whether text[start, end) is not part of a longer word (\b only knows ASCII letters). */
function isWholeWord(text, start, end) {
  return (
    !/[\p{L}\p{M}\p{N}_]$/u.test(text.slice(Math.max(0, start - 2), start)) &&
    !/^[\p{L}\p{M}\p{N}_]/u.test(text.slice(end, end + 2))
  );
}

/**
 * First case-insensitive match of matchedText within noteText[from, to). The
 * search runs on the original note, because lowering it first can change its
 * length ("İ" lowers to two code points) and shift the offsets (#411). Any
 * whitespace run matches any other, since chunk text has its whitespace collapsed.
 * With wholeWord, "Pain" matches "pain" or "pains" but not "painting".
 */
export function resolveMatchedTextRange(
  noteText,
  matchedText,
  from = 0,
  to = noteText.length,
  { wholeWord = false } = {}
) {
  if (typeof matchedText !== 'string' || matchedText.trim() === '') {
    return null;
  }

  const pattern = matchedText
    .trim()
    .split(/\s+/u)
    .map((word) => word.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&'))
    .join('\\s+');
  // Every word is escaped; only literal words joined by \s+ reach the RegExp.
  // eslint-disable-next-line security/detect-non-literal-regexp
  const expression = new RegExp(wholeWord ? `${pattern}(?:e?s)?` : pattern, 'giu');
  for (const match of noteText.slice(from, to).matchAll(expression)) {
    const start = from + match.index;
    const end = start + match[0].length;
    if (!wholeWord || isWholeWord(noteText, start, end)) return { start, end };
  }
  return null;
}

function parseConfidence(value) {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number.parseFloat(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

/**
 * Seed the note-relative annotation model from a full-text processing response.
 * Chunk-relative text attributions are converted to note offsets (falling back
 * to a matched-text search). Returns one annotation per aggregated HPO term that
 * resolves to at least one span. All seeded annotations have origin 'auto'.
 */
export function seedAnnotationsFromResponse({ note, response }) {
  const noteText = typeof note === 'string' ? note : '';
  const chunks = Array.isArray(response?.processed_chunks) ? response.processed_chunks : [];
  const terms = Array.isArray(response?.aggregated_hpo_terms) ? response.aggregated_hpo_terms : [];
  // Findings should not depend on note text; only span resolution does. When the
  // note is empty we still create span-less annotations so terms reach findings.
  if (terms.length === 0) return [];

  const noteCpToUtf16 = buildCodepointToUtf16Map(noteText);
  const noteMaxCp = noteCpToUtf16 ? noteCpToUtf16.length - 1 : noteText.length;
  const toNoteUtf16 = (cpIndex) => (noteCpToUtf16 ? noteCpToUtf16.at(cpIndex) : cpIndex);

  const chunkOffsets = resolveChunkOffsetsInNote(noteText, chunks);
  const chunkById = new Map(chunks.map((chunk) => [String(chunk?.chunk_id), chunk]));
  const chunkCpMaps = new Map();

  function getChunkCpMap(chunkId, chunkText) {
    if (!chunkText) return null;
    if (!chunkCpMaps.has(chunkId)) {
      chunkCpMaps.set(chunkId, buildCodepointToUtf16Map(chunkText));
    }
    return chunkCpMaps.get(chunkId);
  }

  // Note range of a whole chunk: API offsets first, else where its text sits in the note.
  function chunkRange(chunkId) {
    const chunk = chunkById.get(String(chunkId));
    if (!chunk) return null;
    const { start_char: rawStart, end_char: rawEnd } = chunk;
    if (
      Number.isInteger(rawStart) &&
      Number.isInteger(rawEnd) &&
      rawStart >= 0 &&
      rawStart < rawEnd &&
      rawEnd <= noteMaxCp
    ) {
      return { start: toNoteUtf16(rawStart), end: toNoteUtf16(rawEnd) };
    }
    const offset = chunkOffsets.get(String(chunkId));
    const chunkText = typeof chunk.text === 'string' ? chunk.text : chunk.chunk_text;
    return offset != null && chunkText ? { start: offset, end: offset + chunkText.length } : null;
  }

  // Note position of a chunk whose text sits there verbatim, so chunk-relative
  // attribution offsets can be added to it. Chunk text has its whitespace
  // collapsed, so a chunk that crosses a line break has no such position.
  function verbatimChunkStart(chunkId) {
    const chunk = chunkById.get(String(chunkId));
    const chunkText = typeof chunk?.text === 'string' ? chunk.text : chunk?.chunk_text;
    if (
      chunkText &&
      Number.isInteger(chunk.start_char) &&
      chunk.start_char >= 0 &&
      chunk.start_char <= noteMaxCp
    ) {
      const utf16Start = toNoteUtf16(chunk.start_char);
      if (noteText.startsWith(chunkText, utf16Start)) {
        return utf16Start;
      }
    }
    return chunkOffsets.get(String(chunkId)) ?? null;
  }

  // Text searched within the given chunks, or within the whole note only when
  // none of them has a note position: a whole-note search takes the first
  // occurrence, which may be another sentence (#411).
  function findInChunks(text, chunkIds, options) {
    const ranges = chunkIds.map(chunkRange).filter(Boolean);
    if (ranges.length === 0) {
      return resolveMatchedTextRange(noteText, text, 0, noteText.length, options);
    }
    for (const { start, end } of ranges) {
      const found = resolveMatchedTextRange(noteText, text, start, end, options);
      if (found) return found;
    }
    return null;
  }

  const validTerms = terms.filter(
    (term) => term && typeof term.hpo_id === 'string' && typeof term.name === 'string'
  );
  const seeded = validTerms.map((term) => ({ term, spans: exactSpans(term) }));
  const exact = seeded.flatMap(({ spans }) => spans);

  return seeded.map(({ term, spans }, index) => {
    // Fallback (#463): label matching finds no span for e.g. normal findings or
    // non-English notes, but the API names the evidence chunk; highlight it. A chunk
    // that already holds another term's exact span is skipped, because merging would
    // swallow that span and its negation styling.
    if (spans.length === 0) {
      const evidenceIds =
        term.top_evidence_chunk_id != null
          ? [term.top_evidence_chunk_id]
          : Array.isArray(term.source_chunk_ids)
            ? term.source_chunk_ids
            : [];
      evidenceIds
        .map(chunkRange)
        .filter(Boolean)
        .filter(({ start, end }) => !exact.some((s) => s.start < end && s.end > start))
        .forEach(({ start, end }) => spans.push({ start, end, text: noteText.slice(start, end) }));
    }

    // Keep terms even when no note span resolves: they still belong in the
    // findings list (e.g. inferred terms without offsets). Such annotations
    // simply produce no highlight in the note.
    const confidence = parseConfidence(term.confidence);
    const temporality = normalizeTemporality(term.temporality);
    return {
      id: `auto-${term.hpo_id}-${index}`,
      hpoId: term.hpo_id,
      label: term.name,
      status: normalizeFindingStatus(term.status, term.excluded),
      spans,
      origin: 'auto',
      confidence,
      ...(temporality ? { temporality } : {}),
      ...(Array.isArray(term.modifiers) && term.modifiers.length > 0
        ? { modifiers: term.modifiers }
        : {}),
      ...(Array.isArray(term.warnings) && term.warnings.length > 0
        ? { warnings: term.warnings }
        : {}),
    };
  });

  // Attributed spans, else the term label found verbatim in the note.
  function exactSpans(term) {
    const spans = (Array.isArray(term.text_attributions) ? term.text_attributions : [])
      .map((attr) => {
        const base = verbatimChunkStart(attr?.chunk_id);

        if (base != null) {
          const chunkKey = String(attr?.chunk_id);
          const chunk = chunkById.get(chunkKey);
          const chunkText = typeof chunk?.text === 'string' ? chunk.text : chunk?.chunk_text;
          const chunkCpMap = getChunkCpMap(chunkKey, chunkText);
          const rawStart = Math.max(0, attr.start_char ?? 0);
          const rawEnd = Math.max(0, attr.end_char ?? 0);
          const relStart = chunkCpMap
            ? chunkCpMap.at(Math.min(rawStart, chunkCpMap.length - 1))
            : rawStart;
          const relEnd = chunkCpMap
            ? chunkCpMap.at(Math.min(rawEnd, chunkCpMap.length - 1))
            : rawEnd;
          const start = Math.max(0, Math.min(base + relStart, noteText.length));
          const end = Math.max(0, Math.min(base + relEnd, noteText.length));
          if (end > start) return { start, end, text: noteText.slice(start, end) };
        }

        const resolved = findInChunks(attr?.matched_text_in_chunk, [attr?.chunk_id]);
        return resolved
          ? { ...resolved, text: noteText.slice(resolved.start, resolved.end) }
          : null;
      })
      .filter(Boolean)
      .sort((a, b) => a.start - b.start);

    // Fallback: some backends (notably the grounded LLM extractor) return
    // terms with no usable text attributions. If the term's own label appears
    // in its source chunks, locate it so the term is still highlighted.
    if (spans.length === 0) {
      const sourceIds = [
        term.top_evidence_chunk_id,
        ...(Array.isArray(term.source_chunk_ids) ? term.source_chunk_ids : []),
      ].filter((id) => id != null);
      const byLabel = findInChunks(term.name, sourceIds, { wholeWord: true });
      if (byLabel) {
        spans.push({
          start: byLabel.start,
          end: byLabel.end,
          text: noteText.slice(byLabel.start, byLabel.end),
        });
      }
    }

    return spans;
  }
}

/**
 * Derive ordered note segments from the annotation model. Overlapping spans are
 * merged and their term/annotation ids unioned, so a highlighted run can carry
 * multiple linked phenotypes (preserving the multi-term tooltip behavior).
 */
export function buildSegmentsFromAnnotations(noteText, annotations) {
  const text = typeof noteText === 'string' ? noteText : '';
  const labelById = new Map();
  const ranges = [];

  (Array.isArray(annotations) ? annotations : []).forEach((ann) => {
    if (!ann || typeof ann.hpoId !== 'string') return;
    labelById.set(ann.hpoId, ann.label);
    (Array.isArray(ann.spans) ? ann.spans : []).forEach((span) => {
      if (!span || span.end <= span.start || span.end > text.length) return;
      // Only highlight when the stored span still matches the current note text.
      // The clinical note is not persisted (redacted on reload), so stale offsets
      // must degrade to plain text instead of slicing garbage out of "[redacted]".
      if (typeof span.text === 'string' && text.slice(span.start, span.end) !== span.text) return;
      ranges.push({
        start: span.start,
        end: span.end,
        termIds: [ann.hpoId],
        annotationIds: [ann.id],
        manual: ann.origin === 'manual',
        negated: ann.status === 'negated',
      });
    });
  });

  const modifierRanges = collectModifierRanges(text, annotations, ranges);

  if (ranges.length === 0 && modifierRanges.length === 0) {
    return [{ key: 'plain-note', text, highlighted: false }];
  }

  ranges.sort((left, right) => left.start - right.start);

  const merged = [];
  for (const range of ranges) {
    const previous = merged[merged.length - 1];
    if (previous && range.start < previous.end) {
      previous.end = Math.max(previous.end, range.end);
      previous.termIds = [...new Set([...previous.termIds, ...range.termIds])];
      previous.annotationIds = [...new Set([...previous.annotationIds, ...range.annotationIds])];
      previous.manual = previous.manual || range.manual;
      // A merged run reads as excluded only when every linked term is negated
      previous.negated = previous.negated && range.negated;
    } else {
      merged.push({ ...range });
    }
  }

  const runs = [
    ...merged.map((range) => ({ ...range, kind: 'finding' })),
    ...modifierRanges.map((range) => ({ ...range, kind: 'modifier' })),
  ].sort((left, right) => left.start - right.start);

  const segments = [];
  let cursor = 0;
  runs.forEach((range, index) => {
    if (range.start > cursor) {
      segments.push({
        key: `plain-${index}-${cursor}`,
        text: text.slice(cursor, range.start),
        highlighted: false,
      });
    }
    if (range.kind === 'modifier') {
      // Modifier evidence is shown, not edited: it is not a highlighted
      // annotation, so it opens no popover and adds no finding.
      segments.push({
        key: `modifier-${index}-${range.start}`,
        text: text.slice(range.start, range.end),
        highlighted: false,
        modifier: true,
        termIds: range.termIds,
        modifierIds: range.modifierIds,
        tooltip: range.labels.join(', '),
        findingTooltip: range.termIds.map((id) => `${labelById.get(id) || id} (${id})`).join(', '),
      });
      cursor = range.end;
      return;
    }
    segments.push({
      key: `mark-${index}-${range.start}`,
      text: text.slice(range.start, range.end),
      highlighted: true,
      termIds: range.termIds,
      annotationIds: range.annotationIds,
      manual: Boolean(range.manual),
      negated: Boolean(range.negated),
      tooltip: range.termIds.map((id) => `${labelById.get(id) || id} (${id})`).join(', '),
    });
    cursor = range.end;
  });

  if (cursor < text.length) {
    segments.push({ key: `plain-tail-${cursor}`, text: text.slice(cursor), highlighted: false });
  }

  return segments;
}

/**
 * Build a codepoint-index -> UTF-16 code-unit index table when the text
 * contains non-BMP characters (surrogate pairs). Returns null for BMP-only
 * text so the fast path does zero allocations.
 */
function buildCodepointToUtf16Map(text) {
  let hasSurrogate = false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdfff) {
      hasSurrogate = true;
      break;
    }
  }
  if (!hasSurrogate) return null;

  const map = [];
  let utf16 = 0;
  for (const ch of text) {
    map.push(utf16);
    utf16 += ch.length;
  }
  map.push(utf16);
  return map;
}

/**
 * Collect the note ranges quoted by modifier segments ({ start, end, text }).
 * Backend offsets are 0-based Unicode codepoint indices; convert to UTF-16
 * indices when non-BMP characters are present. A range is dropped when its
 * quoted text no longer matches the note (redacted or edited text) or when it
 * overlaps a finding span, which wins: chunk-fallback finding spans can cover
 * a whole sentence including the modifier words.
 * Overlapping modifier ranges are merged and keep every linked finding.
 */
function collectModifierRanges(text, annotations, findingRanges) {
  const ranges = [];
  const cpToUtf16 = buildCodepointToUtf16Map(text);
  const maxCodepoints = cpToUtf16 ? cpToUtf16.length - 1 : text.length;

  (Array.isArray(annotations) ? annotations : []).forEach((ann) => {
    if (!ann || typeof ann.hpoId !== 'string' || !Array.isArray(ann.modifiers)) return;
    ann.modifiers.forEach((modifier) => {
      if (!modifier || typeof modifier.term_id !== 'string') return;
      const label = `${modifier.label || modifier.term_id} (${modifier.term_id})`;
      (Array.isArray(modifier.segments) ? modifier.segments : []).forEach((segment) => {
        const rawStart = segment?.start;
        const rawEnd = segment?.end;
        if (!Number.isInteger(rawStart) || !Number.isInteger(rawEnd)) return;
        if (rawStart < 0 || rawEnd <= rawStart || rawEnd > maxCodepoints) return;
        const start = cpToUtf16 ? cpToUtf16.at(rawStart) : rawStart;
        const end = cpToUtf16 ? cpToUtf16.at(rawEnd) : rawEnd;
        if (typeof segment.text !== 'string' || segment.text.length === 0) return;
        if (text.slice(start, end) !== segment.text) return;
        if (findingRanges.some((f) => f.start < end && f.end > start)) return;
        ranges.push({
          start,
          end,
          termIds: [ann.hpoId],
          modifierIds: [modifier.term_id],
          labels: [label],
        });
      });
    });
  });

  ranges.sort((left, right) => left.start - right.start);
  const merged = [];
  for (const range of ranges) {
    const previous = merged[merged.length - 1];
    if (previous && range.start < previous.end) {
      previous.end = Math.max(previous.end, range.end);
      previous.termIds = [...new Set([...previous.termIds, ...range.termIds])];
      previous.modifierIds = [...new Set([...previous.modifierIds, ...range.modifierIds])];
      previous.labels = [...new Set([...previous.labels, ...range.labels])];
    } else {
      merged.push({ ...range });
    }
  }
  return merged;
}

function uniqueBy(items, keyOf) {
  const byKey = new Map();
  items.forEach((item) => {
    const key = keyOf(item);
    if (key && !byKey.has(key)) byKey.set(key, item);
  });
  return [...byKey.values()];
}

/**
 * Collapse the annotation model into a deduped, term-level findings list for the
 * response receipt. A term reported with different assertions becomes one finding
 * by the export rule (see selectReport), with the other reports in `also_reported`.
 * A manual annotation overrides the automatic ones, and marks the term 'manual'.
 */
export function deriveFindingsFromAnnotations(annotations) {
  const byTerm = new Map();
  (Array.isArray(annotations) ? annotations : []).forEach((ann) => {
    if (!ann || typeof ann.hpoId !== 'string') return;
    if (!byTerm.has(ann.hpoId)) byTerm.set(ann.hpoId, []);
    byTerm.get(ann.hpoId).push(ann);
  });

  return [...byTerm.values()].map((group) => {
    const manual = group.filter((ann) => ann.origin === 'manual');
    const candidates = manual.length > 0 ? manual : group;
    const lead = candidates.at(selectReport(candidates).index);
    const alsoReported = disagreeingReports(lead.status, group);
    // Modifiers qualify the reported polarity, so an excluded twin does not lend its own.
    const modifiers = uniqueBy(
      group.filter((ann) => ann.status === lead.status).flatMap((ann) => ann.modifiers ?? []),
      (modifier) => modifier?.term_id
    );
    const warnings = uniqueBy(
      group.flatMap((ann) => ann.warnings ?? []),
      (warning) =>
        warning && `${warning.code || ''}|${warning.term_id || ''}|${warning.message || ''}`
    );
    return {
      hpo_id: lead.hpoId,
      name: lead.label,
      label: lead.label,
      status: lead.status,
      confidence: lead.confidence ?? null,
      origin: manual.length > 0 ? 'manual' : lead.origin,
      ...(lead.temporality ? { temporality: lead.temporality } : {}),
      ...(alsoReported.length > 0 ? { also_reported: alsoReported } : {}),
      ...(modifiers.length > 0 ? { modifiers } : {}),
      ...(warnings.length > 0 ? { warnings } : {}),
    };
  });
}

/**
 * Trim leading/trailing whitespace from a raw selection while keeping the
 * character offsets consistent with the trimmed text. A mouse drag commonly
 * grabs surrounding whitespace; without this the stored span text (trimmed) no
 * longer matches noteText.slice(start, end) and the highlight is dropped.
 * Returns null for a whitespace-only selection.
 */
export function trimSelection(rawText, start, end) {
  const raw = typeof rawText === 'string' ? rawText : '';
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const leading = raw.length - raw.replace(/^\s+/, '').length;
  const trailing = raw.length - raw.replace(/\s+$/, '').length;
  return { text: trimmed, start: start + leading, end: end - trailing };
}

/**
 * Compute note-relative {start, end} character offsets for a DOM selection range
 * within a container whose text content equals the note text. Uses DOM Range
 * text measurement so both Text and Element range endpoints resolve natively.
 * Returns null if the range cannot be resolved or is collapsed.
 */
export function computeSelectionOffsets(container, range) {
  if (!container || !range) return null;

  const doc = container.ownerDocument || (typeof document !== 'undefined' ? document : null);
  if (!doc || typeof doc.createRange !== 'function') return null;

  try {
    if (!container.contains(range.startContainer) || !container.contains(range.endContainer)) {
      return null;
    }

    const startRange = doc.createRange();
    startRange.selectNodeContents(container);
    startRange.setEnd(range.startContainer, range.startOffset);

    const endRange = doc.createRange();
    endRange.selectNodeContents(container);
    endRange.setEnd(range.endContainer, range.endOffset);

    let start = startRange.toString().length;
    let end = endRange.toString().length;
    if (end < start) {
      const swap = start;
      start = end;
      end = swap;
    }
    return end > start ? { start, end } : null;
  } catch {
    return null;
  }
}
