/**
 * Pinia Store for Conversation State Management
 *
 * Centralizes query history and collected phenotypes with automatic persistence
 * using pinia-plugin-persistedstate v4. Provides state management for the chat
 * interface with configurable history limits.
 *
 * @module stores/conversation
 */

import { defineStore } from 'pinia';
import { ref, computed } from 'vue';
import { useFullTextCurationStore } from './fullTextCuration';
import { useDiseaseRankingStore } from './diseaseRanking';
import {
  disagreeingReports,
  isExcluded,
  normalizeTemporality,
  reportsOf,
  selectReport,
} from '../utils/assertion';

/**
 * Storage key for persistence - must match persist.key config
 * @private
 */
const STORAGE_KEY = 'phentrieve-conversation';
const REDACTED_QUERY_PLACEHOLDER = '[redacted]';

/**
 * Check if there's persisted conversation data in localStorage
 * Used to determine if skeleton loading should be shown
 * @private
 * @returns {boolean} True if persisted data with content exists
 */
function hasPersistedData() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (!stored) return false;
    const parsed = JSON.parse(stored);
    // Only show skeleton if there's actual conversation history to display
    return parsed.queryHistory?.length > 0;
  } catch {
    return false;
  }
}

/**
 * Generate a unique ID for query items
 * @private
 * @returns {string} UUID v4 string
 */
function generateId() {
  // Use crypto.randomUUID if available, fallback to timestamp-based ID
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).substring(2, 11)}`;
}

function normalizeRedactedQuery(redactedQuery) {
  return typeof redactedQuery === 'string' && redactedQuery.trim()
    ? redactedQuery
    : REDACTED_QUERY_PLACEHOLDER;
}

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
  if (Array.isArray(sanitized.processed_chunks)) {
    sanitized.processed_chunks = sanitized.processed_chunks.map((chunk) => {
      if (!chunk || typeof chunk !== 'object') return chunk;
      const sanitizedChunk = { ...chunk, text: '' };
      delete sanitizedChunk.assertion_details;
      return sanitizedChunk;
    });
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

function stripSessionOnlyRawQueries(state) {
  if (!state || typeof state !== 'object') {
    return state;
  }

  return {
    ...state,
    collectedPhenotypes: sanitizePersistedTerms(state.collectedPhenotypes),
    queryHistory: Array.isArray(state.queryHistory)
      ? state.queryHistory.map(
          ({
            rawQuerySessionOnly: _rawQuerySessionOnly,
            submittedQuerySessionOnly: _submittedQuerySessionOnly,
            ...item
          }) => ({
            ...item,
            redactedQuery: REDACTED_QUERY_PLACEHOLDER,
            response: sanitizePersistedResponse(item.response),
          })
        )
      : state.queryHistory,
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
    })
  );
}

export const useConversationStore = defineStore(
  'conversation',
  () => {
    // ===========================
    // State
    // ===========================

    /**
     * Whether the store is currently hydrating from localStorage
     * Only true if there's persisted data to load (avoids showing skeleton for empty state)
     * @type {import('vue').Ref<boolean>}
     */
    const isHydrating = ref(hasPersistedData());

    /**
     * Query history array (newest first)
     * @type {import('vue').Ref<Array<Object>>}
     */
    const queryHistory = ref([]);

    /**
     * Collected phenotypes from query results
     * @type {import('vue').Ref<Array<Object>>}
     */
    const collectedPhenotypes = ref([]);

    /**
     * Maximum number of queries to keep in history
     * @type {import('vue').Ref<number>}
     */
    const maxHistoryLength = ref(50);

    /**
     * Whether the collection panel is visible
     * @type {import('vue').Ref<boolean>}
     */
    const showCollectionPanel = ref(false);

    /**
     * Monotonic counter incremented on resetAll() (session-only, unpersisted)
     * so mounted components can clear local drafts and patient metadata on logout.
     * @type {import('vue').Ref<number>}
     */
    const sessionResetCount = ref(0);

    // ===========================
    // Computed Properties
    // ===========================

    /**
     * Current number of queries in history
     * @type {import('vue').ComputedRef<number>}
     */
    const conversationLength = computed(() => queryHistory.value.length);

    /**
     * Whether there is any conversation history
     * @type {import('vue').ComputedRef<boolean>}
     */
    const hasConversation = computed(() => queryHistory.value.length > 0);

    /**
     * Current number of collected phenotypes
     * @type {import('vue').ComputedRef<number>}
     */
    const phenotypeCount = computed(() => collectedPhenotypes.value.length);

    /**
     * Whether there are any collected phenotypes
     * @type {import('vue').ComputedRef<boolean>}
     */
    const hasPhenotypes = computed(() => collectedPhenotypes.value.length > 0);

    /**
     * Whether the store is ready (hydration complete)
     * @type {import('vue').ComputedRef<boolean>}
     */
    const isReady = computed(() => !isHydrating.value);

    // ===========================
    // Query History Actions
    // ===========================

    /**
     * Add a new query to history
     *
     * @param {Object} queryItem - Query item to add
     * @param {string} queryItem.query - The query text
     * @param {boolean} [queryItem.loading=true] - Loading state
     * @param {Object|null} [queryItem.response=null] - Response data
     * @param {string|null} [queryItem.error=null] - Error message
     * @param {string} [queryItem.type='query'] - Query type ('query' or 'textProcess')
     * @returns {string} The generated ID for the query item
     */
    function pruneEvictedCurationTurns(evictedItems) {
      if (!Array.isArray(evictedItems) || evictedItems.length === 0) return;
      try {
        const curationStore = useFullTextCurationStore();
        evictedItems.forEach((evicted) => {
          if (evicted?.id) curationStore.dropTurn(evicted.id);
        });
      } catch {
        // Store may not be active in isolated unit tests
      }
    }

    function addQuery(queryItem) {
      const id = generateId();
      const rawQuery = typeof queryItem.query === 'string' ? queryItem.query : '';
      const item = {
        id,
        timestamp: new Date().toISOString(),
        loading: true,
        response: null,
        error: null,
        type: 'query',
        ...queryItem,
        query: REDACTED_QUERY_PLACEHOLDER,
        redactedQuery: normalizeRedactedQuery(queryItem.redactedQuery),
        rawQuerySessionOnly: rawQuery,
      };

      queryHistory.value.unshift(item);

      // Trim history if exceeds max length and drop evicted curation turns
      if (queryHistory.value.length > maxHistoryLength.value) {
        const evicted = queryHistory.value.splice(maxHistoryLength.value);
        pruneEvictedCurationTurns(evicted);
      }

      return id;
    }

    /**
     * Update a query's response by ID
     *
     * @param {string} id - Query item ID
     * @param {Object|null} responseData - Response data
     * @param {string|null} [error=null] - Error message
     */
    function updateQueryResponse(id, responseData, error = null) {
      const item = findQueryById(id);
      if (item) {
        item.response = responseData;
        item.error = error;
        item.loading = false;
      }
    }

    /**
     * Find a query history item by ID
     *
     * @param {string} id - Query item ID
     * @returns {Object|null} Matching query or null
     */
    function findQueryById(id) {
      return queryHistory.value.find((item) => item.id === id) || null;
    }

    /**
     * Get the most recent query item
     *
     * @returns {Object|null} Most recent query or null
     */
    function getLatestQuery() {
      return queryHistory.value.length > 0 ? queryHistory.value[0] : null;
    }

    /**
     * Clear all query history
     */
    function clearConversation() {
      const evicted = [...queryHistory.value];
      queryHistory.value = [];
      pruneEvictedCurationTurns(evicted);
      try {
        useFullTextCurationStore().clearAll();
      } catch {
        // Store may not be active in isolated unit tests
      }
    }

    // ===========================
    // Phenotype Collection Actions
    // ===========================

    /**
     * Add a phenotype to the collection
     *
     * @param {Object} phenotype - Phenotype to add
     * @param {string} phenotype.hpo_id - HPO term ID
     * @param {string} phenotype.label - HPO term label
     * @param {string} [queryAssertionStatus] - Assertion status from query context
     * @returns {boolean} True if added, false if duplicate (a report that disagrees
     *   with the collected one is merged into it)
     */
    function addPhenotype(phenotype, queryAssertionStatus = null) {
      // Determine assertion status with priority:
      // 1. From phenotype object directly
      // 2. From queryAssertionStatus parameter
      // 3. From latest query response
      // 4. Default to 'affirmed'
      let assertionStatus = phenotype.assertion_status;

      if (!assertionStatus) {
        const latestQuery = getLatestQuery();
        const responseAssertionStatus = latestQuery?.response?.query_assertion_status || null;
        assertionStatus = queryAssertionStatus || responseAssertionStatus || 'affirmed';
      }

      const existing = collectedPhenotypes.value.find((item) => item.hpo_id === phenotype.hpo_id);
      if (existing) {
        mergeReports(existing, { ...phenotype, assertion_status: assertionStatus });
        return false;
      }

      collectedPhenotypes.value.push({
        ...phenotype,
        added_at: new Date().toISOString(),
        assertion_status: assertionStatus,
      });

      // Auto-show panel when first phenotype is added
      if (collectedPhenotypes.value.length === 1) {
        showCollectionPanel.value = true;
      }

      return true;
    }

    /**
     * Merge another report of an already collected term into its entry: observed wins
     * over excluded, and the report that loses stays visible in `also_reported`.
     */
    function mergeReports(entry, incoming) {
      const reports = [...reportsOf(entry), ...reportsOf(incoming)];
      const leadIndex = entry.assertion_set_by_user ? 0 : selectReport(reports).index;
      const lead = reports.at(leadIndex);
      if (leadIndex > 0) {
        entry.assertion_status = lead.status;
        entry.temporality = lead.temporality;
      }
      const alsoReported = disagreeingReports(lead.status, reports);
      if (alsoReported.length > 0) entry.also_reported = alsoReported;
    }

    /**
     * Remove a phenotype from the collection by index
     *
     * @param {number} index - Index of phenotype to remove
     * @returns {Object|null} Removed phenotype or null
     */
    function removePhenotype(index) {
      if (index >= 0 && index < collectedPhenotypes.value.length) {
        return collectedPhenotypes.value.splice(index, 1)[0];
      }
      return null;
    }

    /**
     * Toggle assertion status of a phenotype (affirmed <-> negated)
     *
     * @param {number} index - Index of phenotype
     */
    function toggleAssertionStatus(index) {
      let phenotype = null;
      if (index >= 0 && index < collectedPhenotypes.value.length) {
        // Safe array index access after explicit bounds check.
        // eslint-disable-next-line security/detect-object-injection
        phenotype = collectedPhenotypes.value[index];
      }
      if (phenotype) {
        const reports = reportsOf(phenotype);
        const next = isExcluded(phenotype.assertion_status) ? 'affirmed' : 'negated';
        phenotype.assertion_status = next;
        phenotype.assertion_set_by_user = true;
        // Choosing the other side of a conflict swaps the two reports
        const chosen = reports.find((report) => report.status === next);
        if (chosen) {
          phenotype.temporality = normalizeTemporality(chosen.temporality);
          phenotype.also_reported = disagreeingReports(next, reports);
        }
      }
    }

    /**
     * Clear all collected phenotypes
     */
    function clearPhenotypes() {
      collectedPhenotypes.value = [];
    }

    /**
     * Toggle collection panel visibility
     */
    function toggleCollectionPanel() {
      showCollectionPanel.value = !showCollectionPanel.value;
    }

    // ===========================
    // Global Actions
    // ===========================

    /**
     * Reset all conversation state
     */
    function resetAll() {
      clearConversation();
      clearPhenotypes();
      showCollectionPanel.value = false;
      sessionResetCount.value += 1;
      try {
        useDiseaseRankingStore().clearCase();
      } catch {
        // Store may not be active in isolated unit tests
      }
    }

    /**
     * Set maximum history length
     *
     * @param {number} value - New max length
     */
    function setMaxHistoryLength(value) {
      const normalized = Math.max(1, Number(value) || 50);
      maxHistoryLength.value = normalized;
      // Trim if current history exceeds new limit and drop evicted curation turns
      if (queryHistory.value.length > normalized) {
        const evicted = queryHistory.value.splice(normalized);
        pruneEvictedCurationTurns(evicted);
      }
    }

    /**
     * Get estimated storage size
     *
     * @returns {Object} Storage size info
     */
    function getStorageSize() {
      const size = JSON.stringify({
        queryHistory: queryHistory.value,
        collectedPhenotypes: collectedPhenotypes.value,
      }).length;

      return {
        bytes: size,
        kb: (size / 1024).toFixed(2),
        formatted: size < 1024 ? `${size} bytes` : `${(size / 1024).toFixed(1)} KB`,
      };
    }

    // ===========================
    // Return Public API
    // ===========================

    return {
      // State
      isHydrating,
      queryHistory,
      collectedPhenotypes,
      maxHistoryLength,
      showCollectionPanel,
      sessionResetCount,

      // Computed
      isReady,
      conversationLength,
      hasConversation,
      phenotypeCount,
      hasPhenotypes,

      // Query Actions
      addQuery,
      updateQueryResponse,
      findQueryById,
      getLatestQuery,
      clearConversation,

      // Phenotype Actions
      addPhenotype,
      removePhenotype,
      toggleAssertionStatus,
      clearPhenotypes,
      toggleCollectionPanel,

      // Global Actions
      resetAll,
      setMaxHistoryLength,
      getStorageSize,
    };
  },
  {
    // pinia-plugin-persistedstate v4 configuration
    persist: {
      key: STORAGE_KEY,
      storage: localStorage,
      serializer: {
        serialize: (state) => JSON.stringify(stripSessionOnlyRawQueries(state)),
        deserialize: (state) => JSON.parse(state),
      },
      pick: ['queryHistory', 'collectedPhenotypes', 'maxHistoryLength', 'showCollectionPanel'],
      // Signal hydration complete after restore (pinia-plugin-persistedstate v4 hook)
      afterHydrate: (ctx) => {
        ctx.store.queryHistory = sanitizeHydratedQueryHistory(ctx.store.queryHistory);
        // Pinia auto-unwraps refs, so direct assignment works
        ctx.store.isHydrating = false;
      },
    },
  }
);
