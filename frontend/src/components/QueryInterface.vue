<template>
  <div class="search-container mx-auto px-2">
    <!-- Clean Search Bar with Integrated Button. Sticky once results exist, so
         the results scroll with the page underneath it; not while the advanced
         options are open, which can be taller than the viewport. -->
    <div
      data-testid="search-bar-container"
      class="search-bar-container pt-0 px-2 pb-2 pa-sm-3"
      :class="{ 'search-bar-container--sticky': hasConversation && !showAdvancedOptions }"
    >
      <QueryForm
        v-model="queryText"
        :is-text-process-mode-active="isTextProcessModeActive"
        :is-loading="isLoading"
        :compact="hasConversation"
        :query-input-label="$t('queryInterface.accessibility.queryInputLabel')"
        :query-input-description="getQueryInputDescription()"
        :text-process-input-label="$t('queryInterface.accessibility.textProcessInputLabel')"
        :text-process-input-description="getTextProcessInputDescription()"
        :search-button-label="$t('queryInterface.accessibility.searchButton')"
        @submit="submitQuery"
        @cancel="queryInterfaceController.cancelQuery()"
      />

      <QueryModeControls
        :is-text-process-mode-active="isTextProcessModeActive"
        :is-loading="isLoading"
        :show-advanced-options="showAdvancedOptions"
        :show-auto-switch-notice="showAutoSwitchNotice"
        :auto-switch-notice-label="getAutoSwitchNoticeLabel()"
        @set-mode="setMode"
        @toggle-advanced="toggleAdvancedOptions"
      />

      <!-- Advanced Options Panel -->
      <AdvancedOptionsPanel
        v-bind="advancedOptions"
        :default-llm-model="defaultTextProcessLlmOptions.llmModel"
        :default-llm-mode="defaultTextProcessLlmOptions.llmMode"
        :visible="showAdvancedOptions"
        :disabled="isLoading"
        :available-models="availableModels"
        :available-languages="availableLanguages"
        :is-text-process-mode-active="isTextProcessModeActive"
        v-on="advancedOptionListeners"
      />
    </div>

    <!-- Chat-like conversation interface -->
    <div ref="conversationContainer" class="conversation-container">
      <ConversationTurn
        v-for="(item, index) in conversationStore.queryHistory"
        :key="item.id"
        class="mb-4"
        :item="item"
        :text="getHistoryDisplayQuery(item)"
        :collapsible="index >= OPEN_TURNS && !item.loading"
        :open="isTurnOpen(item, index)"
        :note-expanded="isUserNoteExpanded(item.id)"
        :query-options="curationQueryOptions"
        :collected-phenotypes="conversationStore.collectedPhenotypes"
        @toggle="toggleTurn(item.id)"
        @toggle-note="toggleUserNote(item.id)"
        @add-to-collection="handleAddToCollection"
        @add-all-to-collection="handleAddAllToCollection"
      />
    </div>

    <QueryResultActions
      v-model:subject-id="phenopacketSubjectId"
      v-model:sex="phenopacketSex"
      v-model:date-of-birth="phenopacketDateOfBirth"
      v-model:export-error-visible="exportErrorVisible"
      :phenotypes="conversationStore.collectedPhenotypes"
      :panel-open="conversationStore.showCollectionPanel"
      :sex-options="sexOptions"
      :export-error-message="exportErrorMessage"
      :dismiss-label="$t('common.dismiss')"
      @toggle-panel="toggleCollectionPanel"
      @update:panel-open="conversationStore.showCollectionPanel = $event"
      @remove="removePhenotype"
      @toggle-assertion="toggleAssertionStatus"
      @export-text="exportPhenotypes"
      @export-json="onExportPhenopacket"
      @clear="clearPhenotypeCollection"
    />

    <PiiReviewDialog
      v-model="piiReviewDialogVisible"
      :text="pendingPiiSubmission?.text || ''"
      :findings="pendingPiiSubmission?.scanResult?.findings || []"
      @cancel="cancelPiiReview"
      @continue="continueWithPiiRedaction"
    />
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, reactive, ref, watch } from 'vue';
import { useI18n } from 'vue-i18n';
import { useRoute, useRouter } from 'vue-router';
import ConversationTurn from './ConversationTurn.vue';
import AdvancedOptionsPanel from './AdvancedOptionsPanel.vue';
import PiiReviewDialog from './PiiReviewDialog.vue';
import QueryForm from './query/QueryForm.vue';
import QueryModeControls from './query/QueryModeControls.vue';
import QueryResultActions from './query/QueryResultActions.vue';
import PhentrieveService from '../services/PhentrieveService';
import { logService } from '../services/logService';
import { useQueryPreferencesStore } from '../stores/queryPreferences';
import { useConversationStore } from '../stores/conversation';
import { useAdvancedOptions } from '../composables/useAdvancedOptions';
import { usePhenotypeCollection } from '../composables/usePhenotypeCollection';
import { useQueryInterfaceController } from '../composables/useQueryInterfaceController';
import { usePiiReviewFlow } from '../composables/usePiiReviewFlow';

defineOptions({
  name: 'QueryInterface',
});

const DEFAULT_TEXT_PROCESS_LLM_OPTIONS = Object.freeze({
  llmModel: 'gemini-3.1-flash-lite',
  llmMode: 'two_phase',
  extractModifiers: false,
});
const REDACTED_QUERY_PLACEHOLDER = '[redacted]';

const { t, locale } = useI18n();
const route = useRoute();
const router = useRouter();
const conversationStore = useConversationStore();
const hasConversation = computed(() => conversationStore.hasConversation);
const queryPreferencesStore = useQueryPreferencesStore();
const piiReviewFlow = usePiiReviewFlow({ logService });
const { piiReviewDialogVisible, pendingPiiSubmission } = piiReviewFlow;

const {
  showAdvancedOptions,
  numResults,
  similarityThreshold,
  splitThreshold,
  chunkRetrievalThreshold,
  aggregatedTermConfidence,
  inputTextLengthThreshold,
  windowSize,
  stepSize,
  minSegmentLength,
  numResultsPerChunk,
  resetToDefaults,
} = useAdvancedOptions();

const {
  phenopacketSubjectId,
  phenopacketSex,
  phenopacketDateOfBirth,
  addPhenotype: addToPhenotypeCollection,
  removePhenotype,
  toggleAssertionStatus,
  clearCollection: clearPhenotypeCollection,
  toggleCollectionPanel,
  exportCollectionAsText: exportPhenotypes,
  exportAsPhenopacket: exportPhenotypesAsPhenopacket,
} = usePhenotypeCollection();

// Component state
const conversationContainer = ref(null);
const queryText = ref('');
const selectedModel = ref(null); // Will be set from API config
const availableModels = ref([]); // Populated from API /info endpoint
const modelsLoading = ref(true); // Track model loading state
const selectedLanguage = ref(null); // null = backend auto-detects the text language
const availableLanguages = computed(() => [
  { text: t('common.auto'), value: null },
  { text: 'English', value: 'en' },
  { text: 'German (Deutsch)', value: 'de' },
  { text: 'French (Français)', value: 'fr' },
  { text: 'Spanish (Español)', value: 'es' },
  { text: 'Dutch (Nederlands)', value: 'nl' },
]);
const isLoading = ref(false);
const userHasScrolled = ref(false);
const shouldScrollToTop = ref(false);
const sexOptions = computed(() => [
  { title: t('phenopacket.sexUnknown'), value: 0 },
  { title: t('phenopacket.sexFemale'), value: 1 },
  { title: t('phenopacket.sexMale'), value: 2 },
  { title: t('phenopacket.sexOther'), value: 3 },
]);
const forceEndpointMode = ref(null);
const modeSelectionSource = ref(null);
const autoSwitchSuppressed = ref(false);
const expandedUserNotes = ref({});
// Rendering dozens of turns with all their findings takes seconds and hundreds of MB, so
// older ones are one line until they are opened.
const OPEN_TURNS = 3;
const reopenedTurns = ref(new Set());
const defaultTextProcessLlmOptions = DEFAULT_TEXT_PROCESS_LLM_OPTIONS;
const textProcessOptions = ref({
  extractionBackend: 'llm',
  ...DEFAULT_TEXT_PROCESS_LLM_OPTIONS,
});
const chunkingStrategy = ref('sliding_window_punct_conj_cleaned');
const semanticModelForChunking = ref(null);
const retrievalModelForTextProcess = ref(null);
const noAssertionDetectionForTextProcess = ref(false);
const assertionPreferenceForTextProcess = ref('dependency');
const topTermPerChunkForAggregation = ref(false);
// Phenopacket export error surface (snackbar feedback)
const exportErrorVisible = ref(false);
const exportErrorMessage = ref('');

// Determine if text processing mode is active based on text length or user force setting
const isTextProcessModeActive = computed(() => {
  if (forceEndpointMode.value) {
    return forceEndpointMode.value === 'textProcess';
  }
  return queryText.value.length > inputTextLengthThreshold.value;
});
const showAutoSwitchNotice = computed(
  () => modeSelectionSource.value === 'auto' && forceEndpointMode.value === 'textProcess'
);
// Query parameters reused when a curator re-queries a single span / selection.
const curationQueryOptions = computed(() => ({
  model_name: selectedModel.value,
  language: selectedLanguage.value,
  num_results: 8,
  similarity_threshold: similarityThreshold.value,
}));
// Access includeDetails from Pinia store (persisted in localStorage)
const includeDetails = computed({
  get: () => queryPreferencesStore.includeDetails,
  set: (value) => queryPreferencesStore.setIncludeDetails(value),
});

// Everything the advanced options panel edits, passed on as its props and update events
const advancedOptions = reactive({
  selectedModel,
  selectedLanguage,
  includeDetails,
  similarityThreshold,
  forceEndpointMode,
  textProcessOptions,
  chunkingStrategy,
  windowSize,
  stepSize,
  chunkRetrievalThreshold,
  aggregatedTermConfidence,
  noAssertionDetectionForTextProcess,
  splitThreshold,
  minSegmentLength,
  numResultsPerChunk,
  topTermPerChunkForAggregation,
});
const advancedOptionListeners = Object.fromEntries(
  Object.keys(advancedOptions).map((name) => [
    `update:${name}`,
    (value) => Reflect.set(advancedOptions, name, value),
  ])
);

const queryInterfaceController = useQueryInterfaceController({
  state: {
    queryText,
    uiLocale: locale,
    selectedModel,
    availableModels,
    modelsLoading,
    isLoading,
    shouldScrollToTop,
    userHasScrolled,
    showAdvancedOptions,
    forceEndpointMode,
    isTextProcessModeActive,
    selectedLanguage,
    similarityThreshold,
    numResults,
    includeDetails,
    expandedUserNotes,
    textProcessOptions,
    chunkingStrategy,
    windowSize,
    stepSize,
    splitThreshold,
    minSegmentLength,
    semanticModelForChunking,
    retrievalModelForTextProcess,
    chunkRetrievalThreshold,
    numResultsPerChunk,
    noAssertionDetectionForTextProcess,
    assertionPreferenceForTextProcess,
    aggregatedTermConfidence,
    topTermPerChunkForAggregation,
  },
  conversationStore,
  piiReviewFlow,
  route,
  router,
  nextTick,
  service: PhentrieveService,
  logService,
});

watch(
  () => conversationStore.sessionResetCount,
  () => {
    queryInterfaceController.cancelQuery({ restoreText: false });
    piiReviewFlow.cancelPiiReview();
    queryText.value = '';
    phenopacketSubjectId.value = '';
    phenopacketSex.value = null;
    phenopacketDateOfBirth.value = null;
  }
);

watch(
  () => conversationStore.queryHistory.length,
  (newLength) => {
    logService.debug('Query history updated', {
      newHistoryLength: newLength,
    });
    nextTick(() => {
      if (shouldScrollToTop.value && !userHasScrolled.value) {
        scrollToTop();
      }
    });
  }
);

watch(selectedModel, (newModel, oldModel) => {
  if (oldModel !== null) {
    // Avoid resetting on initial mount
    logService.info('Model changed', { newModel: newModel, oldModel: oldModel });
    // Reset some query-specific settings to defaults when model changes
    resetToDefaults();
    logService.info('Reset query-specific settings to defaults due to model change.');
  }
});

watch(queryText, (newValue, oldValue) => {
  if (typeof newValue !== 'string') {
    return;
  }

  if (newValue.length <= inputTextLengthThreshold.value) {
    autoSwitchSuppressed.value = false;
  }

  if (
    !autoSwitchSuppressed.value &&
    forceEndpointMode.value !== 'textProcess' &&
    newValue.length > inputTextLengthThreshold.value &&
    oldValue.length <= inputTextLengthThreshold.value
  ) {
    forceEndpointMode.value = 'textProcess';
    modeSelectionSource.value = 'auto';
  }
});

/**
 * Wrapper around usePhenotypeCollection.exportAsPhenopacket that surfaces
 * errors via a snackbar instead of letting them propagate unhandled.
 * The composable throws on failure (intentionally, so it stays testable
 * and accessibility-friendly); this function catches and renders.
 */
function onExportPhenopacket() {
  try {
    exportPhenotypesAsPhenopacket();
  } catch (error) {
    exportErrorMessage.value = t('queryInterface.phenotypeCollection.exportError');
    exportErrorVisible.value = true;
    // The composable already logs via logService.error; no need to re-log.
    void error;
  }
}

function handleAddToCollection(phenotype) {
  addToPhenotypeCollection(phenotype);
  // The store opens the drawer only on the first add; later adds rely on the row check + FAB badge
}

function handleAddAllToCollection(phenotypes) {
  if (!Array.isArray(phenotypes)) {
    return;
  }

  phenotypes.forEach((phenotype) => {
    addToPhenotypeCollection(phenotype);
  });
}

/**
 * Fetch available embedding models from API /info endpoint
 * Falls back to BioLORD if API is unavailable
 */
function fetchAvailableModels() {
  return queryInterfaceController.fetchAvailableModels();
}

function scrollToTop() {
  nextTick(() => {
    // The page scrolls (not the conversation), so jump the page back to the
    // newest turn under the sticky search bar.
    const container = conversationContainer.value;
    if (container) {
      container.closest?.('.main-container')?.scrollTo?.({ top: 0, behavior: 'auto' });
    }
    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
      window.scrollTo({ top: 0, behavior: 'auto' });
    }
  });
}

function getTextProcessInputDescription() {
  const base = t('queryInterface.accessibility.textProcessInputDescription');
  return isLoading.value
    ? `${base} ${t('queryInterface.accessibility.processingInProgress')}`
    : base;
}

function getQueryInputDescription() {
  const base = t('queryInterface.accessibility.queryInputDescription');
  return isLoading.value ? `${base} ${t('queryInterface.accessibility.searchInProgress')}` : base;
}

function getAutoSwitchNoticeLabel() {
  const translated = t('queryInterface.modeSwitch.autoFullTextNotice');
  return translated && translated !== 'queryInterface.modeSwitch.autoFullTextNotice'
    ? translated
    : 'Switched to Full Text for longer research text';
}

function getHistoryDisplayQuery(item) {
  const submittedQuery =
    typeof item?.submittedQuerySessionOnly === 'string' ? item.submittedQuerySessionOnly : '';
  if (submittedQuery.trim()) {
    return submittedQuery;
  }

  const redactedQuery = typeof item?.redactedQuery === 'string' ? item.redactedQuery : '';
  if (redactedQuery.trim() && redactedQuery !== REDACTED_QUERY_PLACEHOLDER) {
    return redactedQuery;
  }

  const rawQuery = typeof item?.rawQuerySessionOnly === 'string' ? item.rawQuerySessionOnly : '';
  if (rawQuery.trim()) {
    return rawQuery;
  }

  // After a reload only the placeholder is left; say why instead of showing it.
  const stored = typeof item?.query === 'string' ? item.query : '';
  return stored === REDACTED_QUERY_PLACEHOLDER ? t('queryInterface.textNotStored') : stored;
}

function isTurnOpen(item, index) {
  return index < OPEN_TURNS || item.loading || reopenedTurns.value.has(item.id);
}

function toggleTurn(turnId) {
  if (!reopenedTurns.value.delete(turnId)) reopenedTurns.value.add(turnId);
}

function isUserNoteExpanded(turnId) {
  return Boolean(Reflect.get(expandedUserNotes.value, turnId));
}

function toggleUserNote(turnId) {
  const nextExpandedUserNotes = { ...expandedUserNotes.value };
  Reflect.set(nextExpandedUserNotes, turnId, !Reflect.get(expandedUserNotes.value, turnId));
  expandedUserNotes.value = nextExpandedUserNotes;
}

function setMode(mode) {
  if (mode === 'query' && showAutoSwitchNotice.value) {
    autoSwitchSuppressed.value = true;
  }
  forceEndpointMode.value = mode;
  modeSelectionSource.value = 'manual';
}

function toggleAdvancedOptions() {
  const nextVisible = !showAdvancedOptions.value;
  showAdvancedOptions.value = nextVisible;
  // Opening settings un-sticks the search bar; jump to top so the panel is not
  // left off-screen when the user was scrolled down through results.
  if (nextVisible && hasConversation.value) {
    scrollToTop();
  }
}

function submitQuery(isAutoSubmit = false) {
  return queryInterfaceController.submitQuery(isAutoSubmit);
}

function cancelPiiReview() {
  piiReviewFlow.cancelPiiReview();
}

function continueWithPiiRedaction(selectedFindingIds) {
  return queryInterfaceController.continueWithPiiRedaction(selectedFindingIds);
}

onBeforeUnmount(() => {
  queryInterfaceController.dispose();
});

// Initialization (formerly created())
fetchAvailableModels();
</script>

<style scoped>
.search-container {
  max-width: 900px; /* Slightly wider for comfort */
  width: 100%;
  margin-top: 0;
}

/* Advanced options panel specific styling */
#advanced-options-panel .text-subtitle-2 {
  font-size: 0.875rem !important;
  color: rgba(var(--v-theme-on-surface), 0.7);
}
#advanced-options-panel .text-caption {
  font-size: 0.75rem !important;
  color: rgba(var(--v-theme-on-surface), 0.7); /* Updated for WCAG AA contrast (7.0:1 ratio) */
}
#advanced-options-panel .v-select,
#advanced-options-panel .v-text-field,
#advanced-options-panel .v-switch {
  font-size: 0.8rem; /* Smaller font for inputs */
}
#advanced-options-panel .v-col {
  padding-top: 8px !important; /* Add top/bottom padding to columns */
  padding-bottom: 8px !important;
  padding-left: 6px !important;
  padding-right: 6px !important;
}
#advanced-options-panel .v-slider {
  margin-top: -4px; /* Adjust slider position slightly */
}

/* Conversation and Bubbles */
/* The conversation grows with the page instead of scrolling in its own box:
   a nested scroll area under a fixed header left only half the screen for
   results on laptop heights. */
.conversation-container {
  min-height: 200px;
  overflow-x: hidden;
  padding: 16px 8px; /* Add some padding */
  margin-bottom: 72px; /* Clear the fixed app footer */
  border-radius: 8px;
}

.search-bar-container--sticky {
  position: sticky;
  top: 0;
  z-index: 5;
  padding-top: 8px !important;
  background: rgb(var(--v-theme-background));
  border-bottom: 1px solid rgba(var(--v-theme-on-surface), 0.08);
  box-shadow: 0 6px 12px -10px rgba(0, 0, 0, 0.35);
}

/* Below this width the fixed top-right actions would sit over the search bar. */
@media (max-width: 1120px) {
  .search-bar-container--sticky {
    padding-top: 48px !important;
  }

  /* Let the last findings scroll clear of the collection button as well as the footer */
  .conversation-container {
    margin-bottom: 152px;
  }
}

/* Accessibility & General UI Polish */
:deep(.text-high-emphasis) {
  color: rgba(var(--v-theme-on-surface), 0.87) !important;
  font-weight: 500;
}
:deep(.v-field--variant-outlined) {
  background-color: rgb(var(--v-theme-surface)) !important;
  box-shadow: none;
}
:deep(.v-field__input) {
  color: rgba(var(--v-theme-on-surface), 0.87) !important;
}
:deep(.v-field__input::placeholder) {
  color: rgba(
    var(--v-theme-on-surface),
    0.7
  ) !important; /* Updated for WCAG AA contrast (7.0:1 ratio) */
}

.v-tooltip > .v-overlay__content {
  font-size: 0.75rem;
  padding: 4px 8px;
}

/* Collection Panel Enhancements */
.v-navigation-drawer .v-list-item-title {
  font-weight: 500;
}
.v-navigation-drawer .v-list-item-subtitle.wrap-text {
  white-space: normal;
  overflow: visible;
  text-overflow: clip;
  display: -webkit-box;
  -webkit-line-clamp: 3; /* Show up to 3 lines */
  -webkit-box-orient: vertical;
  line-height: 1.3em;
  max-height: 3.9em; /* 1.3em * 3 lines */
}
.v-navigation-drawer .v-btn {
  text-transform: none; /* Nicer button text */
}
</style>
