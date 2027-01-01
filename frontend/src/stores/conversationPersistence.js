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
import { createSyncedStorage, mergeById, readStored, storedItems } from './syncedStorage';

const HISTORY_KEY = 'phentrieve-conversation';
const PHENOTYPES_KEY = 'phentrieve-phenotypes';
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
  return storedItems(queryHistory).map(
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

// Earlier versions stored the phenotypes with the history. A tab that still runs one keeps
// doing so, and so does the app after a rollback. This is the last such copy that was merged:
// it tells what the earlier version has added, changed or removed since.
let legacyCopy = null;

const serializePhenotypes = ({ collectedPhenotypes }) =>
  JSON.stringify({
    collectedPhenotypes: sanitizePersistedTerms(collectedPhenotypes),
    ...(legacyCopy?.length && collectedPhenotypes.length ? { legacyPhenotypes: legacyCopy } : {}),
  });

function mergePhenotypes(store, { base, local, remote }) {
  store.collectedPhenotypes = mergeById({
    base,
    local,
    live: store.collectedPhenotypes,
    remote,
    idOf: ({ hpo_id }) => hpo_id,
    // Both sides collected or changed the term: neither report may get lost
    combine: (mine, theirs) => {
      mergeReports(mine, theirs);
      return mine;
    },
  });
}

/**
 * Take over the phenotypes that an earlier version has stored with the history.
 * @returns {boolean} true if there was such a copy, which can be dropped now
 */
function adoptLegacyCopy(store, stored) {
  if (!Array.isArray(stored)) return false;
  const remote = sanitizePersistedTerms(stored);
  const base = legacyCopy ?? [];
  if (remote.length > 0) {
    const local = JSON.parse(serializePhenotypes(store.$state)).collectedPhenotypes;
    mergePhenotypes(store, { base, local, remote });
  } else if (base.length > 0) {
    // Cleared there, maybe by signing out. Without a base it only never had any.
    store.collectedPhenotypes = [];
  }
  legacyCopy = remote;
  phenotypeStorage.save();
  return true;
}

const historyStorage = createSyncedStorage({
  key: HISTORY_KEY,
  delay: 500,
  serialize: ({ queryHistory, maxHistoryLength, showCollectionPanel, collectedPhenotypes }) =>
    JSON.stringify({
      queryHistory: queryHistory.map(serializeQueryItem),
      maxHistoryLength,
      showCollectionPanel,
      // The copy of an earlier version stays until its phenotypes are safe in their own entry
      ...(legacyCopy?.length && collectedPhenotypes.length > 0 && !phenotypeStorage.isSaved()
        ? { collectedPhenotypes: legacyCopy }
        : {}),
    }),
  merge(store, { base, local, remote }) {
    // Only the tab that sent a request can finish it, so others never see it as theirs
    const finished = (items) => storedItems(items).filter((item) => !item.loading);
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
    return adoptLegacyCopy(store, remote.collectedPhenotypes);
  },
});

const phenotypeStorage = createSyncedStorage({
  key: PHENOTYPES_KEY,
  serialize: serializePhenotypes,
  merge(store, { base, local, remote }) {
    mergePhenotypes(store, {
      base: base.collectedPhenotypes,
      local: local.collectedPhenotypes,
      remote: remote.collectedPhenotypes,
    });
    legacyCopy = remote.legacyPhenotypes ?? null;
  },
});

/** `persist` option of the conversation store. The entries are read in this order. */
export const conversationPersistence = [
  {
    ...historyStorage.options,
    // Panel visibility is only read on load; an open tab keeps its own.
    pick: ['queryHistory', 'maxHistoryLength', 'showCollectionPanel'],
    beforeHydrate: ({ store }) => historyStorage.attach(store),
    afterHydrate: ({ store }) => {
      store.queryHistory = sanitizeHydratedQueryHistory(store.queryHistory);
    },
  },
  {
    ...phenotypeStorage.options,
    pick: ['collectedPhenotypes'],
    beforeHydrate: ({ store }) => phenotypeStorage.attach(store),
    afterHydrate: ({ store }) => {
      store.collectedPhenotypes = storedItems(store.collectedPhenotypes);
      legacyCopy = readStored(PHENOTYPES_KEY)?.legacyPhenotypes ?? null;
      if (!adoptLegacyCopy(store, readStored(HISTORY_KEY)?.collectedPhenotypes)) return;
      // The storage may be full: shrink the history first, and remove its copy only after
      // the new entry has been written.
      store.$persist();
      store.$persist();
    },
  },
];
