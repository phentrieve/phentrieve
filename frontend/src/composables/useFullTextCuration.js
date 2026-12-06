/**
 * Orchestration composable for full-text annotation curation of a single turn.
 *
 * Owns the data side of curation: seeds the persisted store from the API
 * response, exposes reactive note `segments` and `findings` derived from the
 * annotation model, runs single-term re-queries through PhentrieveService, and
 * applies mutations (replace / remove / revert / addManual / undo). Visual state
 * (popover/dialog) is owned by the consuming component.
 */
import { computed, ref } from 'vue';
import PhentrieveService from '../services/PhentrieveService';
import { useFullTextCurationStore } from '../stores/fullTextCuration';
import {
  seedAnnotationsFromResponse,
  deriveFindingsFromAnnotations,
} from './useUserNoteAnnotations';

export function useFullTextCuration(turnId) {
  const store = useFullTextCurationStore();
  const noteText = ref('');

  function setNoteText(text) {
    noteText.value = typeof text === 'string' ? text : '';
  }

  function ensureSeeded(item, text) {
    setNoteText(text);
    if (store.isSeeded(turnId)) return;
    // Do not seed (or mark the turn seeded) until the response has arrived;
    // otherwise a component mounted during the loading state would lock in an
    // empty annotation set before the API returns its terms.
    if (!item?.response) return;
    store.seedTurn(
      turnId,
      seedAnnotationsFromResponse({ note: noteText.value, response: item.response })
    );
  }

  const annotations = computed(() => store.annotationsForTurn(turnId));
  const findings = computed(() => deriveFindingsFromAnnotations(annotations.value));
  // Note segments carry a per-term `colourSlot` (#562); reuse the store's
  // per-turn memoized layout so the curator and receipt compute it once.
  const colouredLayout = computed(() => store.getColouredLayout(turnId, noteText.value));
  const segments = computed(() => colouredLayout.value.segments);
  const colourSlots = computed(() => colouredLayout.value.colourSlots);
  const canUndo = computed(() => store.canUndo(turnId));

  async function requery(text, options = {}, requestOptions = {}) {
    const payload = {
      text,
      model_name: options.model_name,
      language: options.language ?? null,
      num_results: options.num_results ?? 8,
      similarity_threshold: options.similarity_threshold ?? 0.1,
      query_assertion_language: options.language ?? null,
      detect_query_assertion: true,
      include_details: true,
    };
    const data = requestOptions?.signal
      ? await PhentrieveService.queryHpo(payload, { signal: requestOptions.signal })
      : await PhentrieveService.queryHpo(payload);
    return {
      assertion: data?.query_assertion_status ?? null,
      results: Array.isArray(data?.results) ? data.results : [],
    };
  }

  function annotationById(id) {
    return annotations.value.find((a) => a.id === id) || null;
  }

  function replace(annotationId, term, assertion) {
    store.replaceTerm(turnId, annotationId, {
      hpoId: term.hpo_id,
      label: term.label,
      status: assertion,
    });
  }

  function remove(annotationId) {
    store.removeAnnotation(turnId, annotationId);
  }

  function revert(annotationId) {
    store.revert(turnId, annotationId);
  }

  function canRevert(annotationId) {
    return store.canRevert(turnId, annotationId);
  }

  function undo() {
    store.undo(turnId);
  }

  function addManual(span, term, assertion) {
    store.addManual(turnId, span, { hpoId: term.hpo_id, label: term.label, status: assertion });
  }

  return {
    ensureSeeded,
    setNoteText,
    noteText,
    annotations,
    findings,
    segments,
    colourSlots,
    canUndo,
    requery,
    annotationById,
    replace,
    remove,
    revert,
    canRevert,
    undo,
    addManual,
  };
}
