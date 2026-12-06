/**
 * Persisted full-text curation store, keyed by conversation turn id.
 *
 * Holds a note-relative annotation model per turn plus a per-turn undo stack and
 * a frozen seed snapshot (used for revert-to-auto). The store is the single
 * source of truth shared by the note curator and the findings receipt, so both
 * stay in sync. Curation survives reload via pinia-plugin-persistedstate.
 */
import { defineStore } from 'pinia';
import { ref } from 'vue';
import { buildSegmentsFromAnnotations } from '../composables/useUserNoteAnnotations';
import { applyMarkColours, assignMarkColours } from '../utils/markColours';

const MAX_UNDO = 50;
const EMPTY_ANNOTATIONS = Object.freeze([]);

function clone(value) {
  return value == null ? value : JSON.parse(JSON.stringify(value));
}

export const useFullTextCurationStore = defineStore(
  'fullTextCuration',
  () => {
    // turnId -> { seeded, seed: Annotation[], annotations: Annotation[], undoStack: Annotation[][] }
    const turns = ref({});
    // Monotonic counter for manual annotation ids; persisted so ids stay unique across reloads.
    const seq = ref(0);
    // Session-only memoization of coloured segments/slots per turn so note curator
    // and findings receipt share one layout pass instead of recomputing twice.
    const layoutCache = new Map();

    // turnId is a trusted internal conversation turn id (UUID), never user input.
    function getTurn(turnId) {
      // eslint-disable-next-line security/detect-object-injection
      return turns.value[turnId];
    }

    function ensure(turnId) {
      if (!getTurn(turnId)) {
        // eslint-disable-next-line security/detect-object-injection
        turns.value[turnId] = { seeded: false, seed: [], annotations: [], undoStack: [] };
      }
      return getTurn(turnId);
    }

    function pushUndo(turn) {
      turn.undoStack.push(clone(turn.annotations));
      if (turn.undoStack.length > MAX_UNDO) turn.undoStack.shift();
    }

    function seedTurn(turnId, annotations) {
      const turn = ensure(turnId);
      if (turn.seeded) return;
      turn.seed = clone(annotations) || [];
      turn.annotations = clone(annotations) || [];
      turn.seeded = true;
    }

    function isSeeded(turnId) {
      return Boolean(getTurn(turnId)?.seeded);
    }

    function annotationsForTurn(turnId) {
      return getTurn(turnId)?.annotations ?? EMPTY_ANNOTATIONS;
    }

    function canUndo(turnId) {
      return (getTurn(turnId)?.undoStack?.length ?? 0) > 0;
    }

    function canRevert(turnId, id) {
      const turn = getTurn(turnId);
      if (!turn || !id) return false;
      const ann = turn.annotations.find((a) => a.id === id);
      if (!ann || !ann.replacedFrom) return false;
      return turn.seed.some((a) => a.id === id);
    }

    function removeAnnotation(turnId, id) {
      const turn = ensure(turnId);
      pushUndo(turn);
      turn.annotations = turn.annotations.filter((a) => a.id !== id);
    }

    function replaceTerm(turnId, id, term) {
      const turn = ensure(turnId);
      pushUndo(turn);
      turn.annotations = turn.annotations.map((a) => {
        if (a.id !== id) return a;
        const replacedFrom = a.replacedFrom || { hpoId: a.hpoId, label: a.label };
        const next = {
          ...a,
          hpoId: term.hpoId,
          label: term.label,
          status: term.status || a.status,
          origin: 'manual',
          replacedFrom,
        };
        delete next.modifiers;
        delete next.warnings;
        return next;
      });
    }

    function addManual(turnId, span, term) {
      const turn = ensure(turnId);
      pushUndo(turn);
      seq.value += 1;
      turn.annotations = [
        ...turn.annotations,
        {
          id: `manual-${term.hpoId}-${seq.value}`,
          hpoId: term.hpoId,
          label: term.label,
          status: term.status || 'affirmed',
          spans: [clone(span)],
          origin: 'manual',
          confidence: null,
        },
      ];
    }

    function revert(turnId, id) {
      const turn = ensure(turnId);
      const original = turn.seed.find((a) => a.id === id);
      if (!original) return;
      pushUndo(turn);
      turn.annotations = turn.annotations.map((a) => (a.id === id ? clone(original) : a));
    }

    function undo(turnId) {
      const turn = getTurn(turnId);
      if (!turn || turn.undoStack.length === 0) return;
      turn.annotations = turn.undoStack.pop();
    }

    function getColouredLayout(turnId, noteText) {
      const text = typeof noteText === 'string' ? noteText : '';
      const annotations = annotationsForTurn(turnId);
      const cached = layoutCache.get(turnId);
      if (cached && cached.noteText === text && cached.annotations === annotations) {
        return cached.layout;
      }
      const rawSegments = buildSegmentsFromAnnotations(text, annotations);
      const colourSlots = assignMarkColours(rawSegments);
      const segments = applyMarkColours(rawSegments, colourSlots);
      const layout = { segments, colourSlots };
      layoutCache.set(turnId, { noteText: text, annotations, layout });
      return layout;
    }

    function dropTurn(turnId) {
      // eslint-disable-next-line security/detect-object-injection
      delete turns.value[turnId];
      layoutCache.delete(turnId);
    }

    function clearAll() {
      turns.value = {};
      layoutCache.clear();
    }

    return {
      turns,
      seq,
      seedTurn,
      isSeeded,
      annotationsForTurn,
      getColouredLayout,
      canUndo,
      canRevert,
      removeAnnotation,
      replaceTerm,
      addManual,
      revert,
      undo,
      dropTurn,
      clearAll,
    };
  },
  {
    persist: {
      key: 'phentrieve-fulltext-curation',
      storage: localStorage,
      pick: ['turns', 'seq'],
      serializer: {
        serialize: (state) => {
          const sanitizedTurns = {};
          const rawTurns = state?.turns && typeof state.turns === 'object' ? state.turns : {};
          for (const [turnId, turn] of Object.entries(rawTurns)) {
            if (!turn || typeof turn !== 'object') continue;
            const stripSpanText = (list) =>
              Array.isArray(list)
                ? list.map((item) => {
                    if (!item || typeof item !== 'object') return item;
                    const cleaned = { ...item };
                    if ('text' in cleaned) cleaned.text = '';
                    if ('spanText' in cleaned) cleaned.spanText = '';
                    delete cleaned.evidence_text;
                    delete cleaned.qualifier_surface_text;
                    delete cleaned.negated_qualifier;
                    if (Array.isArray(cleaned.spans)) {
                      cleaned.spans = cleaned.spans.map((span) =>
                        span && typeof span === 'object' ? { ...span, text: '' } : span
                      );
                    }
                    if (Array.isArray(cleaned.modifiers)) {
                      cleaned.modifiers = cleaned.modifiers.map((mod) => {
                        if (!mod || typeof mod !== 'object') return mod;
                        const cleanedMod = { ...mod };
                        delete cleanedMod.evidence_text;
                        delete cleanedMod.qualifier_surface_text;
                        delete cleanedMod.negated_qualifier;
                        delete cleanedMod.segments;
                        return cleanedMod;
                      });
                    }
                    return cleaned;
                  })
                : [];
            // Omit undoStack (session-only, up to 50 deep) and raw note span text,
            // while preserving `seeded` so hydrated edits are not overwritten on reload.
            // eslint-disable-next-line security/detect-object-injection
            sanitizedTurns[turnId] = {
              seeded: Boolean(turn.seeded),
              seed: stripSpanText(turn.seed),
              annotations: stripSpanText(turn.annotations),
              undoStack: [],
            };
          }
          return JSON.stringify({ turns: sanitizedTurns, seq: state?.seq ?? 0 });
        },
        deserialize: (raw) => JSON.parse(raw),
      },
    },
  }
);
