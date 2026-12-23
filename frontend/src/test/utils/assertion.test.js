import { describe, it, expect } from 'vitest';
import {
  coversReports,
  disagreeingReports,
  normalizeAssertionStatus,
  normalizeFindingStatus,
  normalizeTemporality,
  selectReport,
} from '../../utils/assertion';
import { seedAnnotationsFromResponse } from '../../composables/useUserNoteAnnotations';
import { toProfileTerm } from '../../stores/diseaseRanking';

describe('assertion vocabulary', () => {
  it.each([
    ['present', 'affirmed'],
    [' Confirmed ', 'affirmed'],
    ['absent', 'negated'],
    ['NORMAL', 'negated'],
    ['possible', 'uncertain'],
    ['unknown', 'unknown'],
    ['something else', 'unknown'],
  ])('maps %s to %s', (raw, expected) => {
    expect(normalizeAssertionStatus(raw)).toBe(expected);
    expect(normalizeFindingStatus(raw)).toBe(expected);
  });

  it('reads a missing status as present only for collected entries, not for API findings', () => {
    expect(normalizeAssertionStatus(undefined)).toBe('affirmed');
    expect(normalizeFindingStatus(undefined)).toBe('unknown');
    expect(normalizeFindingStatus('')).toBe('unknown');
    expect(normalizeFindingStatus('present', true)).toBe('negated');
  });

  it('keeps only temporalities that say something', () => {
    expect(normalizeTemporality('Historical')).toBe('historical');
    expect(normalizeTemporality('current')).toBe('current');
    expect(normalizeTemporality('unknown')).toBeNull();
    expect(normalizeTemporality(undefined)).toBeNull();
  });

  it('never seeds an unrecognized finding status as present', () => {
    const [ann] = seedAnnotationsFromResponse({
      note: 'Seizures.',
      response: {
        processed_chunks: [],
        aggregated_hpo_terms: [{ hpo_id: 'HP:0001250', name: 'Seizure', status: 'indeterminate' }],
      },
    });
    expect(ann.status).toBe('unknown');
  });

  it('ranks an unrecognized status as uncertain in the disease profile', () => {
    expect(toProfileTerm({ hpo_id: 'HP:0001250', assertion_status: 'indeterminate' })).toEqual({
      hpo_id: 'HP:0001250',
      assertion: 'uncertain',
    });
  });
});

describe('several reports of one term', () => {
  const current = 'current';
  const historical = 'historical';

  it('lets observed win over excluded in either order and names the other report', () => {
    const negated = { status: 'negated', temporality: current };
    const affirmed = { status: 'affirmed', temporality: historical };
    expect(selectReport([negated, affirmed])).toEqual({ index: 1, alsoReported: [negated] });
    expect(selectReport([affirmed, negated])).toEqual({ index: 0, alsoReported: [negated] });
  });

  it('prefers excluded over hedged and the current over the historical report', () => {
    expect(selectReport([{ status: 'uncertain' }, { status: 'negated' }]).index).toBe(1);
    expect(
      selectReport([
        { status: 'affirmed', temporality: historical },
        { status: 'affirmed', temporality: current },
      ])
    ).toEqual({ index: 1, alsoReported: [] });
  });

  it('lists each disagreeing report once', () => {
    expect(
      disagreeingReports('affirmed', [
        { status: 'negated', temporality: current },
        { status: 'negated', temporality: current },
        { status: 'affirmed', temporality: null },
      ])
    ).toEqual([{ status: 'negated', temporality: current }]);
  });

  it('knows whether a collected entry already carries a finding', () => {
    const entry = { assertion_status: 'affirmed' };
    const conflicting = {
      assertion_status: 'affirmed',
      also_reported: [{ status: 'negated', temporality: null }],
    };
    expect(coversReports(undefined, entry)).toBe(false);
    expect(coversReports(entry, { assertion_status: 'present' })).toBe(true);
    expect(coversReports(entry, conflicting)).toBe(false);
    expect(coversReports(conflicting, { assertion_status: 'absent' })).toBe(true);
    expect(coversReports({ ...entry, assertion_set_by_user: true }, conflicting)).toBe(true);
  });
});
