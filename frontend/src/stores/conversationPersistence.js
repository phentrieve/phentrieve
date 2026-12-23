/**
 * What the conversation store keeps in localStorage, and how it is merged with other tabs.
 *
 * The collected phenotypes have their own small entry: next to the much larger responses
 * of the history they were lost with them when the storage was full.
 *
 * @module stores/conversationPersistence
 */

import { markRaw } from 'vue';
import { mergeReports } from '../utils/assertion';
import { createSyncedStorage, mergeById } from './syncedStorage';

export const HISTORY_KEY = 'phentrieve-conversation';
export const PHENOTYPES_KEY = 'phentrieve-phenotypes';
export const REDACTED_QUERY_PLACEHOLDER = '[redacted]';

function sanitizePersistedAttributions(attributions) {
  if (!Array.isArray(attributions)) return attributions;
  return attributions.map((attr) => {
    if (!attr || typeof attr !== 'object') return attr;
    const sanitized = { ...attr, matched_text_in_chunk: '' };
    if ('chunk_text' in sanitized) sanitized.chunk_text = '';
    if ('evidence_text' in sanitized) delete sanitized.evidence_text;
    return sanitized;
  });
}

function sanitizePersistedTerms(terms) {
  if (!Array.isArray(terms)) return terms;
  return terms.map((term) => {
    if (!term || typeof term !== 'object') return term;
    const sanitized = { ...term };
    delete sanitized.evidence_text;
    delete sanitized.qualifier_surface_text;
    delete sanitized.negated_qualifier;
    delete sanitized.segments;
    if (Array.isArray(sanitized.text_attributions)) {
      sanitized.text_attributions = sanitizePersistedAttributions(sanitized.text_attributions);
    }
    if (Array.isArray(sanitized.modifiers)) {
      sanitized.modifiers = sanitizePersistedTerms(sanitized.modifiers);
    }
    return sanitized;
  });
}

function sanitizePersistedResponse(response) {
  if (!response || typeof response !== 'object') {
    return response;
  }
  const sanitized = { ...response };
  if ('query_text_received' in sanitized) {
    sanitized.query_text_received = REDACTED_QUERY_PLACEHOLDER;
  }
  delete sanitized.query_assertion_details;
  // Without their text the chunks are of no use after a reload, and they are most of the size
  if (Array.isArray(sanitized.processed_chunks)) {
    sanitized.processed_chunk_count = sanitized.processed_chunks.length;
    delete sanitized.processed_chunks;
  }
  if (Array.isArray(sanitized.aggregated_hpo_terms)) {
    sanitized.aggregated_hpo_terms = sanitizePersistedTerms(sanitized.aggregated_hpo_terms);
  }
  if (Array.isArray(sanitized.family_history_findings)) {
    sanitized.family_history_findings = sanitizePersistedTerms(sanitized.family_history_findings);
  }
  if (Array.isArray(sanitized.other_person_findings)) {
    sanitized.other_person_findings = sanitizePersistedTerms(sanitized.other_person_findings);
  }
  return sanitized;
}

/** Responses are replaced, never changed, so making their thousands of objects reactive is waste. */
export function rawResponse(response) {
  return response && typeof response === 'object' ? markRaw(response) : response;
}

function serializeQueryItem({
  rawQuerySessionOnly: _rawQuerySessionOnly,
  submittedQuerySessionOnly: _submittedQuerySessionOnly,
  ...item
}) {
  return {
    ...item,
    redactedQuery: REDACTED_QUERY_PLACEHOLDER,
    response: sanitizePersistedResponse(item.response),
  };
}

function sanitizeHydratedQueryHistory(queryHistory) {
  if (!Array.isArray(queryHistory)) {
    return [];
  }

  return queryHistory.map(
    ({
      rawQuerySessionOnly: _rawQuerySessionOnly,
      submittedQuerySessionOnly: _submittedQuerySessionOnly,
      ...item
    }) => ({
      ...item,
      // A request still in flight at reload can never finish; stop its spinner
      ...(item.loading && !item.response
        ? { loading: false, error: item.error || { userMessageKey: 'errors.requestInterrupted' } }
        : {}),
      query: REDACTED_QUERY_PLACEHOLDER,
      redactedQuery: REDACTED_QUERY_PLACEHOLDER,
      response: rawResponse(item.response),
    })
  );
}

function hasStoredPhenotypes() {
  try {
    return localStorage.getItem(PHENOTYPES_KEY) !== null;
  } catch {
    return false;
  }
}

const historyStorage = createSyncedStorage({
  key: HISTORY_KEY,
  delay: 500,
  serialize: ({ queryHistory, maxHistoryLength, showCollectionPanel, collectedPhenotypes }) =>
    JSON.stringify({
      queryHistory: queryHistory.map(serializeQueryItem),
      maxHistoryLength,
      showCollectionPanel,
      // Versions before the separate entry stored them here; drop them only once moved.
      ...(collectedPhenotypes.length > 0 && !hasStoredPhenotypes()
        ? { collectedPhenotypes: sanitizePersistedTerms(collectedPhenotypes) }
        : {}),
    }),
  merge(store, { base, local, remote }) {
    // Only the tab that sent a request can finish it, so others never see it as theirs
    const finished = (items) => (items ?? []).filter((item) => !item.loading);
    if (remote.maxHistoryLength && remote.maxHistoryLength !== base.maxHistoryLength) {
      store.maxHistoryLength = remote.maxHistoryLength;
    }
    store.queryHistory = mergeById({
      base: finished(base.queryHistory),
      local: local.queryHistory,
      live: store.queryHistory,
      remote: finished(remote.queryHistory),
      idOf: ({ id }) => id,
      adopt: (item) => sanitizeHydratedQueryHistory([item])[0],
      combine: (mine, theirs) =>
        mine.response || !theirs.response ? mine : sanitizeHydratedQueryHistory([theirs])[0],
      newestFirst: true,
    });
    store.setMaxHistoryLength(store.maxHistoryLength);
  },
});

const phenotypeStorage = createSyncedStorage({
  key: PHENOTYPES_KEY,
  serialize: ({ collectedPhenotypes }) =>
    JSON.stringify({ collectedPhenotypes: sanitizePersistedTerms(collectedPhenotypes) }),
  merge(store, { base, local, remote }) {
    store.collectedPhenotypes = mergeById({
      base: base.collectedPhenotypes,
      local: local.collectedPhenotypes,
      live: store.collectedPhenotypes,
      remote: remote.collectedPhenotypes,
      idOf: ({ hpo_id }) => hpo_id,
      // Both tabs collected or changed the term: neither report may get lost
      combine: (mine, theirs) => {
        mergeReports(mine, theirs);
        return mine;
      },
    });
  },
});

/** `persist` option of the conversation store. The entries are read in this order. */
export const conversationPersistence = [
  {
    ...historyStorage.options,
    // Panel visibility is only read on load; an open tab keeps its own.
    pick: ['queryHistory', 'collectedPhenotypes', 'maxHistoryLength', 'showCollectionPanel'],
    beforeHydrate: ({ store }) => historyStorage.attach(store),
    afterHydrate: ({ store }) => {
      store.queryHistory = sanitizeHydratedQueryHistory(store.queryHistory);
      store.isHydrating = false;
    },
  },
  {
    ...phenotypeStorage.options,
    pick: ['collectedPhenotypes'],
    beforeHydrate: ({ store }) => phenotypeStorage.attach(store),
    afterHydrate: ({ store }) => {
      if (store.collectedPhenotypes.length === 0 || hasStoredPhenotypes()) return;
      // Move the phenotypes of an older version. The storage may be full: shrink the
      // history first, and remove its copy only after the new entry has been written.
      store.$persist();
      store.$persist();
    },
  },
];
