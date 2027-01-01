import { describe, expect, it } from 'vitest';
import {
  buildSegmentsFromAnnotations,
  computeSelectionOffsets,
  deriveFindingsFromAnnotations,
  countDocumentWords,
  resolveChunkOffsetsInNote,
  resolveMatchedTextRange,
  seedAnnotationsFromResponse,
  summarizeDocumentQuery,
  trimSelection,
} from '../../composables/useUserNoteAnnotations';

describe('useUserNoteAnnotations', () => {
  it('resolves chunk offsets in order within the note', () => {
    const offsets = resolveChunkOffsetsInNote('alpha beta gamma', [
      { chunk_id: 1, text: 'alpha beta' },
      { chunk_id: 2, text: 'gamma' },
    ]);

    expect(offsets.get(1)).toBe(0);
    expect(offsets.get('1')).toBe(0);
    expect(offsets.get(2)).toBe(11);
  });

  it('falls back to matched text lookup when chunk offsets are unavailable', () => {
    expect(resolveMatchedTextRange('Patient had seizures in clinic.', 'seizures')).toEqual({
      start: 12,
      end: 20,
    });
  });

  it.each([
    ['The painting hangs in the hall. Pain since May.', 'Pain', 'Pain'],
    ['Schmerzpain, dann pain.', 'Pain', 'pain'],
    ['Über den épain hinaus: pain', 'pain', 'pain'],
    ['Recurrent seizures in infancy.', 'Seizure', 'seizures'],
    ['Seizure-like episodes.', 'Seizure', 'Seizure'],
    ['Has muscle\nweakness.', 'Muscle weakness', 'muscle\nweakness'],
    ['A painting.', 'Pain', null],
  ])('matches a label in %j as a whole word', (note, label, expected) => {
    const range = resolveMatchedTextRange(note, label, 0, note.length, { wholeWord: true });
    expect(range && note.slice(range.start, range.end)).toBe(expected);
    if (label === 'pain') expect(range.start).toBe(note.lastIndexOf('pain'));
  });

  it('checks the word boundary outside the searched range too', () => {
    const note = 'A painting.';
    expect(resolveMatchedTextRange(note, 'Pain', 0, 6, { wholeWord: true })).toBeNull();
  });

  it('does not highlight a term label inside an unrelated word', () => {
    const [annotation] = seedAnnotationsFromResponse({
      note: 'He enjoys painting. The pain is new.',
      response: {
        processed_chunks: [],
        aggregated_hpo_terms: [
          { hpo_id: 'HP:0012531', name: 'Pain', status: 'present', text_attributions: [] },
        ],
      },
    });
    expect(annotation.spans).toEqual([{ start: 24, end: 28, text: 'pain' }]);
  });

  it('counts the words of the document summary', () => {
    expect(countDocumentWords('Patient had recurrent seizures.')).toBe(4);
    expect(countDocumentWords('   ')).toBe(0);
    expect(countDocumentWords(null)).toBe(0);
  });

  it('summarizes long document text for the collapsed preview', () => {
    const longQuery =
      'Patient had recurrent seizures and developmental delay documented across multiple visits with additional family history details.';

    expect(summarizeDocumentQuery(longQuery)).toContain('...');
    expect(summarizeDocumentQuery('short note')).toBe('short note');
  });
});

describe('seedAnnotationsFromResponse', () => {
  const note = 'She has microcephaly and feeding problems.';
  const response = {
    processed_chunks: [{ chunk_id: 1, text: 'She has microcephaly and feeding problems.' }],
    aggregated_hpo_terms: [
      {
        hpo_id: 'HP:0000252',
        name: 'Microcephaly',
        status: 'present',
        confidence: 1,
        text_attributions: [
          { chunk_id: 1, start_char: 8, end_char: 20, matched_text_in_chunk: 'microcephaly' },
        ],
      },
      {
        hpo_id: 'HP:0011968',
        name: 'Feeding difficulties',
        status: 'present',
        confidence: 0.9,
        text_attributions: [
          { chunk_id: 1, start_char: 25, end_char: 41, matched_text_in_chunk: 'feeding problems' },
        ],
      },
    ],
  };

  it('builds note-relative auto annotations with origin auto', () => {
    const result = seedAnnotationsFromResponse({ note, response });
    expect(result).toHaveLength(2);
    const micro = result.find((a) => a.hpoId === 'HP:0000252');
    expect(micro.label).toBe('Microcephaly');
    expect(micro.origin).toBe('auto');
    expect(micro.status).toBe('affirmed');
    expect(micro.confidence).toBe(1);
    expect(micro.spans[0]).toMatchObject({ start: 8, end: 20, text: 'microcephaly' });
  });

  it('maps absent/present status to negated/affirmed', () => {
    const r = seedAnnotationsFromResponse({
      note,
      response: {
        ...response,
        aggregated_hpo_terms: [{ ...response.aggregated_hpo_terms[0], status: 'absent' }],
      },
    });
    expect(r[0].status).toBe('negated');
  });

  it('locates a span by the term label when text attributions do not resolve', () => {
    const labelNote =
      'Her developmental course showed severe intellectual disability without regression.';
    const r = seedAnnotationsFromResponse({
      note: labelNote,
      response: {
        processed_chunks: [],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0010864',
            name: 'Severe intellectual disability',
            status: 'present',
            confidence: 1,
            text_attributions: [],
          },
        ],
      },
    });
    expect(r).toHaveLength(1);
    expect(r[0].spans).toHaveLength(1);
    expect(labelNote.slice(r[0].spans[0].start, r[0].spans[0].end).toLowerCase()).toBe(
      'severe intellectual disability'
    );
  });

  it('highlights the evidence chunk when neither attributions nor the label match (#463)', () => {
    const germanNote = 'Der Patient hat keine Krampfanfälle. Er hat eine Ataxie.';
    const r = seedAnnotationsFromResponse({
      note: germanNote,
      response: {
        processed_chunks: [
          {
            chunk_id: 1,
            text: 'Der Patient hat keine Krampfanfälle.',
            start_char: 0,
            end_char: 36,
          },
          { chunk_id: 2, text: 'Er hat eine Ataxie.' },
        ],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            status: 'negated',
            top_evidence_chunk_id: 1,
            source_chunk_ids: [1],
            text_attributions: [],
          },
          {
            hpo_id: 'HP:0001251',
            name: 'Ataxia',
            status: 'present',
            source_chunk_ids: [2],
            text_attributions: [],
          },
        ],
      },
    });
    expect(r[0].spans).toEqual([
      { start: 0, end: 36, text: 'Der Patient hat keine Krampfanfälle.' },
    ]);
    expect(r[1].spans).toEqual([{ start: 37, end: 56, text: 'Er hat eine Ataxie.' }]);
  });

  it('does not let the chunk fallback swallow another term exact span (#463)', () => {
    const shared = 'Keine Krampfanfälle, aber Ataxie.';
    const r = seedAnnotationsFromResponse({
      note: shared,
      response: {
        processed_chunks: [{ chunk_id: 1, text: shared }],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            status: 'negated',
            top_evidence_chunk_id: 1,
            text_attributions: [],
          },
          {
            hpo_id: 'HP:0001251',
            name: 'Ataxia',
            status: 'present',
            text_attributions: [{ chunk_id: 1, start_char: 26, end_char: 32 }],
          },
        ],
      },
    });
    expect(r[0].spans).toEqual([]);
    expect(r[1].spans).toEqual([{ start: 26, end: 32, text: 'Ataxie' }]);
  });

  it('keeps a term with no resolvable span (empty spans) so it still appears in findings', () => {
    const r = seedAnnotationsFromResponse({
      note,
      response: {
        processed_chunks: [{ chunk_id: 9, text: 'unrelated' }],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:9999999',
            name: 'Inferred term',
            status: 'present',
            confidence: 0.5,
            text_attributions: [
              { chunk_id: 9, start_char: 0, end_char: 0, matched_text_in_chunk: 'nowhere-in-note' },
            ],
          },
        ],
      },
    });
    expect(r).toHaveLength(1);
    expect(r[0].spans).toHaveLength(0);
    expect(deriveFindingsFromAnnotations(r)).toHaveLength(1);
  });

  it('falls back to matched-text search when offsets do not resolve', () => {
    const r = seedAnnotationsFromResponse({
      note,
      response: {
        processed_chunks: [{ chunk_id: 9, text: 'unrelated' }],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0000252',
            name: 'Microcephaly',
            status: 'present',
            confidence: 1,
            text_attributions: [
              { chunk_id: 9, start_char: 0, end_char: 0, matched_text_in_chunk: 'microcephaly' },
            ],
          },
        ],
      },
    });
    expect(r[0].spans[0]).toMatchObject({ start: 8, end: 20 });
  });

  it('finds attributed text inside its chunk when the chunk crosses a line break (#411)', () => {
    const lineBreakNote = 'History: seizures in infancy.\nNow: recurrent\n  seizures since May.';
    const start = lineBreakNote.indexOf('Now');
    const r = seedAnnotationsFromResponse({
      note: lineBreakNote,
      response: {
        processed_chunks: [
          // Chunk text has its whitespace collapsed; positions point at the raw note.
          {
            chunk_id: 1,
            text: 'Now: recurrent seizures since May.',
            start_char: start,
            end_char: lineBreakNote.length,
          },
        ],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            text_attributions: [
              {
                chunk_id: 1,
                start_char: 5,
                end_char: 23,
                matched_text_in_chunk: 'recurrent seizures',
              },
            ],
          },
        ],
      },
    });
    expect(r[0].spans).toEqual([
      { start: start + 5, end: start + 25, text: 'recurrent\n  seizures' },
    ]);
  });

  it('highlights an evidence chunk whose hyphenated word was rejoined', () => {
    const hyphenNote = 'Der Patient zeigt eine Mikro-\nzephalie.';
    const start = hyphenNote.indexOf('Patient');
    const end = hyphenNote.length - 1;
    const r = seedAnnotationsFromResponse({
      note: hyphenNote,
      response: {
        processed_chunks: [
          {
            chunk_id: 1,
            text: 'Patient zeigt eine Mikrozephalie',
            start_char: start,
            end_char: end,
          },
        ],
        aggregated_hpo_terms: [
          { hpo_id: 'HP:0000252', name: 'Microcephaly', top_evidence_chunk_id: 1 },
        ],
      },
    });
    expect(r[0].spans).toEqual([{ start, end, text: 'Patient zeigt eine Mikro-\nzephalie' }]);
  });

  it('keeps matched-text offsets exact after characters that lowercase to two (#411)', () => {
    const r = seedAnnotationsFromResponse({
      note: 'İİ Patient has seizures.',
      response: {
        processed_chunks: [],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            text_attributions: [{ chunk_id: 9, matched_text_in_chunk: 'Seizures' }],
          },
        ],
      },
    });
    expect(r[0].spans).toEqual([{ start: 15, end: 23, text: 'seizures' }]);
  });

  it('looks for the label in the source chunk, not the first mention in the note (#411)', () => {
    const r = seedAnnotationsFromResponse({
      note: 'No hypotonia at birth. Today marked hypotonia.',
      response: {
        processed_chunks: [
          { chunk_id: 1, text: 'No hypotonia at birth.', start_char: 0, end_char: 22 },
          { chunk_id: 2, text: 'Today marked hypotonia.', start_char: 23, end_char: 46 },
        ],
        aggregated_hpo_terms: [
          { hpo_id: 'HP:0001252', name: 'Hypotonia', source_chunk_ids: [2], text_attributions: [] },
        ],
      },
    });
    expect(r[0].spans).toEqual([{ start: 36, end: 45, text: 'hypotonia' }]);
  });

  it('seeds ruled-out findings (normal, absent, excluded) as negated (#404)', () => {
    const r = seedAnnotationsFromResponse({
      note: 'Normal intellect. No seizures. Mild hypotonia.',
      response: {
        processed_chunks: [],
        aggregated_hpo_terms: [
          { hpo_id: 'HP:0001249', name: 'Intellectual disability', status: 'normal' },
          { hpo_id: 'HP:0001250', name: 'Seizure', status: 'absent' },
          { hpo_id: 'HP:0001252', name: 'Hypotonia', status: 'present', excluded: true },
          { hpo_id: 'HP:0001263', name: 'Global developmental delay', status: 'present' },
        ],
      },
    });
    expect(r.map((a) => a.status)).toEqual(['negated', 'negated', 'negated', 'affirmed']);
  });

  it('converts Python codepoint offsets for chunks and attributions after non-BMP characters', () => {
    // 🧬 is 1 Python codepoint but 2 UTF-16 code units in JS.
    const emojiNote = '🧬 Intro. 🧬 She has microcephaly.';
    // Codepoints:
    // '🧬'(0), ' '(1), 'Intro. '(2..8), '🧬'(9), ' '(10), 'She has '(11..18), 'microcephaly'(19..31), '.'(31)
    // Chunk 2 starts at codepoint 9 ('🧬 She has microcephaly.', length 23 codepoints -> end 32)
    // Inside chunk 2, 'microcephaly' is at codepoints 10..22.
    const r = seedAnnotationsFromResponse({
      note: emojiNote,
      response: {
        processed_chunks: [
          { chunk_id: 1, text: '🧬 Intro.', start_char: 0, end_char: 8 },
          { chunk_id: 2, text: '🧬 She has microcephaly.', start_char: 9, end_char: 32 },
        ],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0000252',
            name: 'Microcephaly',
            status: 'present',
            text_attributions: [
              { chunk_id: 2, start_char: 10, end_char: 22, matched_text_in_chunk: 'microcephaly' },
            ],
          },
        ],
      },
    });

    expect(r[0].spans).toEqual([
      {
        start: emojiNote.indexOf('microcephaly'),
        end: emojiNote.indexOf('microcephaly') + 'microcephaly'.length,
        text: 'microcephaly',
      },
    ]);
  });

  it('converts Python codepoint offsets in chunk fallback ranges after non-BMP characters', () => {
    const emojiNote = '🧬 Keine Krampfanfälle.';
    // Codepoints: '🧬'(0), ' '(1), 'Keine Krampfanfälle.'(2..22)
    const r = seedAnnotationsFromResponse({
      note: emojiNote,
      response: {
        processed_chunks: [
          { chunk_id: 1, text: 'Keine Krampfanfälle.', start_char: 2, end_char: 22 },
        ],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            status: 'negated',
            top_evidence_chunk_id: 1,
            text_attributions: [],
          },
        ],
      },
    });

    expect(r[0].spans).toEqual([
      {
        start: emojiNote.indexOf('Keine Krampfanfälle.'),
        end: emojiNote.length,
        text: 'Keine Krampfanfälle.',
      },
    ]);
  });
});

describe('buildSegmentsFromAnnotations', () => {
  const note = 'She has microcephaly and feeding problems.';
  const annotations = [
    {
      id: 'a1',
      hpoId: 'HP:0000252',
      label: 'Microcephaly',
      status: 'affirmed',
      origin: 'auto',
      spans: [{ start: 8, end: 20, text: 'microcephaly' }],
    },
    {
      id: 'a2',
      hpoId: 'HP:0011968',
      label: 'Feeding difficulties',
      status: 'affirmed',
      origin: 'manual',
      spans: [{ start: 25, end: 41, text: 'feeding problems' }],
    },
  ];

  it('emits highlighted + plain segments in order with termIds and annotationIds', () => {
    const segs = buildSegmentsFromAnnotations(note, annotations);
    const highlighted = segs.filter((s) => s.highlighted);
    expect(highlighted).toHaveLength(2);
    expect(highlighted[0].termIds).toContain('HP:0000252');
    expect(highlighted[0].annotationIds).toContain('a1');
    expect(segs.map((s) => s.text).join('')).toBe(note);
  });

  it('flags segments from manual annotations so they can be colored distinctly', () => {
    const segs = buildSegmentsFromAnnotations(note, annotations).filter((s) => s.highlighted);
    // a1 is auto, a2 is manual.
    expect(segs[0].manual).toBe(false);
    expect(segs[1].manual).toBe(true);
  });

  it('flags negated annotations, but not a merged run that also links a present term', () => {
    const negated = annotations.map((ann) =>
      ann.id === 'a1' ? { ...ann, status: 'negated' } : ann
    );
    const segs = buildSegmentsFromAnnotations(note, negated).filter((s) => s.highlighted);
    expect(segs[0].negated).toBe(true);
    expect(segs[1].negated).toBe(false);

    const overlapping = [
      { ...negated[0] },
      { ...negated[0], id: 'a3', hpoId: 'HP:0000253', status: 'affirmed' },
    ];
    const merged = buildSegmentsFromAnnotations(note, overlapping).filter((s) => s.highlighted);
    expect(merged).toHaveLength(1);
    expect(merged[0].negated).toBe(false);
  });

  it('merges overlapping spans and unions termIds', () => {
    const overlap = [
      {
        id: 'x',
        hpoId: 'HP:1',
        label: 'A',
        status: 'affirmed',
        origin: 'auto',
        spans: [{ start: 8, end: 16, text: note.slice(8, 16) }],
      },
      {
        id: 'y',
        hpoId: 'HP:2',
        label: 'B',
        status: 'affirmed',
        origin: 'auto',
        spans: [{ start: 12, end: 20, text: note.slice(12, 20) }],
      },
    ];
    const segs = buildSegmentsFromAnnotations(note, overlap).filter((s) => s.highlighted);
    expect(segs).toHaveLength(1);
    expect(segs[0].termIds).toEqual(expect.arrayContaining(['HP:1', 'HP:2']));
    expect(segs[0].annotationIds).toEqual(expect.arrayContaining(['x', 'y']));
  });

  it('returns a single plain segment when there are no annotations', () => {
    const segs = buildSegmentsFromAnnotations(note, []);
    expect(segs).toEqual([{ key: 'plain-note', text: note, highlighted: false }]);
  });

  it('degrades to plain text when stored span text no longer matches the note (redacted reload)', () => {
    // Note text not persisted; stored offsets/text refer to the original note.
    const segs = buildSegmentsFromAnnotations('[redacted]', annotations);
    expect(segs.some((s) => s.highlighted)).toBe(false);
    expect(segs.map((s) => s.text).join('')).toBe('[redacted]');
  });
});

describe('buildSegmentsFromAnnotations modifier evidence', () => {
  const note = 'Severe hearing loss on the left side.';
  // "Severe" [0,6), "hearing loss" [7,19), "left" [27,31)
  const finding = {
    id: 'auto-HP:0000365-0',
    hpoId: 'HP:0000365',
    label: 'Hearing impairment',
    status: 'affirmed',
    origin: 'auto',
    spans: [{ start: 7, end: 19, text: 'hearing loss' }],
    modifiers: [
      {
        term_id: 'HP:0012828',
        label: 'Severe',
        segments: [{ start: 0, end: 6, text: 'Severe' }],
      },
      {
        term_id: 'HP:0012835',
        label: 'Left',
        segments: [{ start: 27, end: 31, text: 'left' }],
      },
      // Inside the finding span by design: no segments, nothing to mark.
      { term_id: 'HP:0003577', label: 'Congenital onset', segments: [] },
    ],
  };

  it('marks modifier segments in order, linked to their finding, without highlighting them', () => {
    const segs = buildSegmentsFromAnnotations(note, [finding]);
    const modifiers = segs.filter((s) => s.modifier);
    expect(modifiers.map((s) => s.text)).toEqual(['Severe', 'left']);
    expect(modifiers.every((s) => s.highlighted === false)).toBe(true);
    expect(modifiers[0].termIds).toEqual(['HP:0000365']);
    expect(modifiers[0].modifierIds).toEqual(['HP:0012828']);
    expect(modifiers[0].tooltip).toBe('Severe (HP:0012828)');
    expect(modifiers[0].findingTooltip).toBe('Hearing impairment (HP:0000365)');
    expect(segs.filter((s) => s.highlighted).map((s) => s.text)).toEqual(['hearing loss']);
    expect(segs.map((s) => s.text).join('')).toBe(note);
  });

  it('lets a finding span win over an overlapping modifier segment', () => {
    // Chunk-fallback span covering the whole sentence.
    const wide = { ...finding, spans: [{ start: 0, end: note.length, text: note }] };
    const segs = buildSegmentsFromAnnotations(note, [wide]);
    expect(segs.some((s) => s.modifier)).toBe(false);
    expect(segs.map((s) => s.text).join('')).toBe(note);
  });

  it('merges a modifier quoted by two findings and keeps both findings', () => {
    const other = {
      id: 'auto-HP:0001251-1',
      hpoId: 'HP:0001251',
      label: 'Ataxia',
      status: 'affirmed',
      origin: 'auto',
      spans: [],
      modifiers: [
        {
          term_id: 'HP:0012828',
          label: 'Severe',
          segments: [{ start: 0, end: 6, text: 'Severe' }],
        },
      ],
    };
    const segs = buildSegmentsFromAnnotations(note, [finding, other]);
    const severe = segs.filter((s) => s.modifier && s.text === 'Severe');
    expect(severe).toHaveLength(1);
    expect(severe[0].termIds).toEqual(['HP:0000365', 'HP:0001251']);
    expect(segs.map((s) => s.text).join('')).toBe(note);
  });

  it('marks modifiers even when the finding has no resolvable span', () => {
    const segs = buildSegmentsFromAnnotations(note, [{ ...finding, spans: [] }]);
    expect(segs.filter((s) => s.modifier).map((s) => s.text)).toEqual(['Severe', 'left']);
    expect(segs.map((s) => s.text).join('')).toBe(note);
  });

  it('drops stale or malformed modifier offsets', () => {
    const stale = {
      ...finding,
      modifiers: [
        { term_id: 'HP:0012828', label: 'Severe', segments: [{ start: 0, end: 6, text: 'Mild!' }] },
        { term_id: 'HP:0012835', label: 'Left', segments: [{ start: 30, end: 99, text: 'x' }] },
        { term_id: 'HP:0012832', label: 'Bilateral', segments: [{ start: '0', end: 6 }] },
      ],
    };
    const segs = buildSegmentsFromAnnotations(note, [stale]);
    expect(segs.some((s) => s.modifier)).toBe(false);
    expect(buildSegmentsFromAnnotations('[redacted]', [finding]).some((s) => s.modifier)).toBe(
      false
    );
  });
});

describe('deriveFindingsFromAnnotations', () => {
  it('dedupes by hpoId, marks the term manual if any span is manual', () => {
    const findings = deriveFindingsFromAnnotations([
      {
        id: 'a1',
        hpoId: 'HP:1',
        label: 'A',
        status: 'affirmed',
        origin: 'auto',
        confidence: 1,
        spans: [{ start: 0, end: 1, text: 'x' }],
      },
      {
        id: 'a2',
        hpoId: 'HP:1',
        label: 'A',
        status: 'affirmed',
        origin: 'manual',
        confidence: null,
        spans: [{ start: 2, end: 3, text: 'y' }],
      },
      {
        id: 'a3',
        hpoId: 'HP:2',
        label: 'B',
        status: 'negated',
        origin: 'manual',
        confidence: null,
        spans: [{ start: 4, end: 5, text: 'z' }],
      },
    ]);
    expect(findings).toHaveLength(2);
    expect(findings.find((f) => f.hpo_id === 'HP:1').origin).toBe('manual');
    expect(findings.find((f) => f.hpo_id === 'HP:2').status).toBe('negated');
  });

  it('includes terms without spans (findings can exceed note highlights)', () => {
    const findings = deriveFindingsFromAnnotations([
      { id: 'a1', hpoId: 'HP:1', label: 'A', status: 'affirmed', origin: 'auto', spans: [] },
    ]);
    expect(findings).toHaveLength(1);
    expect(findings[0].hpo_id).toBe('HP:1');
  });
});

describe('computeSelectionOffsets', () => {
  it('maps a selection range to note-relative offsets across mixed nodes', () => {
    const container = document.createElement('div');
    container.innerHTML = 'She has <mark>microcephaly</mark> today';
    document.body.appendChild(container);

    const markText = container.querySelector('mark').firstChild;
    const range = document.createRange();
    range.setStart(markText, 0);
    range.setEnd(markText, 'microcephaly'.length);

    // 'She has ' is 8 chars, 'microcephaly' is 12 chars
    expect(computeSelectionOffsets(container, range)).toEqual({ start: 8, end: 20 });
    document.body.removeChild(container);
  });

  it('returns null for a collapsed range', () => {
    const container = document.createElement('div');
    container.textContent = 'plain text';
    const range = document.createRange();
    range.setStart(container.firstChild, 3);
    range.setEnd(container.firstChild, 3);
    expect(computeSelectionOffsets(container, range)).toBeNull();
  });
});

describe('trimSelection', () => {
  it('trims trailing whitespace and shrinks the end offset', () => {
    // A mouse drag commonly grabs a trailing space; offsets must follow the trim.
    expect(trimSelection('uneventful pregnancy ', 172, 193)).toEqual({
      text: 'uneventful pregnancy',
      start: 172,
      end: 192,
    });
  });

  it('trims leading whitespace and grows the start offset', () => {
    expect(trimSelection('  walk', 10, 16)).toEqual({ text: 'walk', start: 12, end: 16 });
  });

  it('leaves a clean selection unchanged', () => {
    expect(trimSelection('does not walk', 647, 660)).toEqual({
      text: 'does not walk',
      start: 647,
      end: 660,
    });
  });

  it('returns null for a whitespace-only selection', () => {
    expect(trimSelection('   ', 5, 8)).toBeNull();
  });
});

describe('modifier codepoint offsets and segment verification', () => {
  it('maps Python codepoint offsets accurately after non-BMP Unicode characters', () => {
    // 🧬 is 1 Python codepoint (index 0) but 2 UTF-16 code units in JS.
    const emojiNote = '🧬 Severe hearing loss.';
    // Python codepoints: '🧬'=0, ' '=1, 'Severe'=2..8, ' '=8, 'hearing loss'=9..21
    const annotations = [
      {
        id: 'auto-HP:0000365-0',
        hpoId: 'HP:0000365',
        label: 'Hearing impairment',
        status: 'affirmed',
        spans: [{ start: 10, end: 22, text: 'hearing loss' }],
        origin: 'auto',
        modifiers: [
          {
            term_id: 'HP:0012828',
            label: 'Severe',
            segments: [{ start: 2, end: 8, text: 'Severe' }],
          },
        ],
      },
    ];

    const segments = buildSegmentsFromAnnotations(emojiNote, annotations);
    const modSeg = segments.find((s) => s.modifier);
    expect(modSeg).toBeTruthy();
    expect(modSeg.text).toBe('Severe');
  });

  it('drops modifier segments that omit segment.text so stale offsets cannot slice redacted text', () => {
    const redactedNote = '[redacted] hearing loss.';
    const annotations = [
      {
        id: 'auto-HP:0000365-0',
        hpoId: 'HP:0000365',
        label: 'Hearing impairment',
        status: 'affirmed',
        spans: [{ start: 11, end: 23, text: 'hearing loss' }],
        origin: 'auto',
        modifiers: [
          {
            term_id: 'HP:0012828',
            label: 'Severe',
            segments: [{ start: 0, end: 6 }],
          },
        ],
      },
    ];

    const segments = buildSegmentsFromAnnotations(redactedNote, annotations);
    expect(segments.some((s) => s.modifier)).toBe(false);
  });
});
