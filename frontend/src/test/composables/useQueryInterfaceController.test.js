import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { computed, ref } from 'vue';
import { useQueryInterfaceController } from '../../composables/useQueryInterfaceController';

function createState(overrides = {}) {
  const state = {
    queryText: ref(''),
    selectedModel: ref(null),
    availableModels: ref([]),
    modelsLoading: ref(true),
    isLoading: ref(false),
    shouldScrollToTop: ref(false),
    userHasScrolled: ref(true),
    showAdvancedOptions: ref(false),
    forceEndpointMode: ref(null),
    selectedLanguage: ref('en'),
    similarityThreshold: ref(0.3),
    numResults: ref(10),
    includeDetails: ref(false),
    expandedUserNotes: ref({}),
    textProcessOptions: ref({
      extractionBackend: 'llm',
      llmModel: 'llm-a',
      llmMode: 'two_phase',
    }),
    chunkingStrategy: ref('sliding_window_punct_conj_cleaned'),
    windowSize: ref(3),
    stepSize: ref(1),
    splitThreshold: ref(0.5),
    minSegmentLength: ref(2),
    semanticModelForChunking: ref(null),
    retrievalModelForTextProcess: ref(null),
    chunkRetrievalThreshold: ref(0.7),
    numResultsPerChunk: ref(3),
    noAssertionDetectionForTextProcess: ref(false),
    assertionPreferenceForTextProcess: ref('dependency'),
    aggregatedTermConfidence: ref(0.75),
    topTermPerChunkForAggregation: ref(false),
    ...overrides,
  };
  state.isTextProcessModeActive = computed(() => state.forceEndpointMode.value === 'textProcess');
  return state;
}

function createController({ state = createState(), routeQuery = {}, piiFindings = false } = {}) {
  const conversationStore = {
    sessionResetCount: 0,
    addQuery: vi.fn(() => 'turn-1'),
    updateQueryResponse: vi.fn(),
  };
  const piiReviewFlow = {
    scanSubmissionForPii: vi.fn(() => ({
      needsReview: piiFindings,
      scanResult: { summary: { high: {}, review: {} } },
    })),
    continueWithPiiRedaction: vi.fn(),
  };
  const router = { replace: vi.fn().mockResolvedValue(undefined) };
  const service = {
    getConfigInfo: vi.fn().mockResolvedValue({
      available_embedding_models: [{ id: 'org/model-a' }, { id: 'org/model-b' }],
      default_embedding_model: 'org/model-b',
    }),
    queryHpo: vi.fn().mockResolvedValue({ results: [] }),
    processText: vi.fn().mockResolvedValue({ processed_chunks: [] }),
  };
  const logService = { info: vi.fn(), debug: vi.fn(), warn: vi.fn(), error: vi.fn() };
  const controller = useQueryInterfaceController({
    state,
    conversationStore,
    piiReviewFlow,
    route: { query: routeQuery },
    router,
    nextTick: (fn) => fn(),
    service,
    logService,
  });
  return { controller, state, conversationStore, piiReviewFlow, router, service };
}

describe('useQueryInterfaceController', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('loads models from the API into the state refs', async () => {
    const { controller, state } = createController();

    await controller.fetchAvailableModels();

    expect(state.availableModels.value).toEqual([
      { text: 'model-a', value: 'org/model-a' },
      { text: 'model-b', value: 'org/model-b' },
    ]);
    expect(state.selectedModel.value).toBe('org/model-b');
    expect(state.modelsLoading.value).toBe(false);
  });

  it('falls back to BioLORD when the config request fails', async () => {
    const { controller, state, service } = createController();
    service.getConfigInfo.mockRejectedValueOnce(new Error('offline'));

    await controller.fetchAvailableModels();

    expect(state.selectedModel.value).toBe('FremyCompany/BioLORD-2023-M');
    expect(state.modelsLoading.value).toBe(false);
  });

  it('applies URL parameters and auto-submits once after models load', async () => {
    const { controller, state, service, router } = createController({
      routeQuery: { text: 'Seizures', model: 'org/model-a', threshold: '0.8' },
    });

    await controller.fetchAvailableModels();

    expect(state.queryText.value).toBe('Seizures');
    expect(state.selectedModel.value).toBe('org/model-a');
    expect(state.similarityThreshold.value).toBe(0.8);
    expect(state.showAdvancedOptions.value).toBe(true);

    await vi.advanceTimersByTimeAsync(300);
    expect(service.queryHpo).toHaveBeenCalledTimes(1);
    expect(service.queryHpo).toHaveBeenCalledWith(
      expect.objectContaining({ text: 'Seizures', similarity_threshold: 0.8 }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    );
    // Auto-submit keeps the query text in the input.
    expect(state.queryText.value).toBe('Seizures');
    // The deep link text is consumed, so a reload does not submit again (#465).
    expect(router.replace).toHaveBeenCalledWith({
      query: { model: 'org/model-a', threshold: '0.8' },
    });
  });

  it('submits a query payload from the refs and clears the input', async () => {
    const state = createState({ queryText: ref('  Seizures  '), selectedModel: ref('m') });
    const { controller, service, conversationStore } = createController({ state });

    await controller.submitQuery();

    expect(service.queryHpo).toHaveBeenCalledWith(
      {
        text: 'Seizures',
        model_name: 'm',
        language: 'en',
        num_results: 10,
        similarity_threshold: 0.3,
        query_assertion_language: 'en',
        detect_query_assertion: true,
        include_details: false,
      },
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    );
    expect(conversationStore.updateQueryResponse).toHaveBeenCalledWith('turn-1', {
      results: [],
    });
    expect(state.queryText.value).toBe('');
    expect(state.isLoading.value).toBe(false);
    expect(state.shouldScrollToTop.value).toBe(true);
    expect(state.userHasScrolled.value).toBe(false);
  });

  it('submits full text with chunking options and expands the user note', async () => {
    const state = createState({
      queryText: ref('Long clinical note'),
      selectedModel: ref('m'),
      forceEndpointMode: ref('textProcess'),
    });
    const { controller, service } = createController({ state });

    await controller.submitQuery();

    expect(service.processText).toHaveBeenCalledWith(
      expect.objectContaining({
        text: 'Long clinical note',
        extractionBackend: 'llm',
        llmModel: 'llm-a',
        semanticModelForChunking: 'm',
        retrievalModelForTextProcess: 'm',
        windowSize: 3,
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    );
    expect(state.expandedUserNotes.value).toEqual({ 'turn-1': true });
    expect(service.processText.mock.calls[0][0]).not.toHaveProperty('extractModifiers');
  });

  it('forwards extractModifiers only when enabled in LLM text-process mode', async () => {
    const llmState = createState({
      queryText: ref('Patient had severe seizures since infancy.'),
      selectedModel: ref('m'),
      forceEndpointMode: ref('textProcess'),
      textProcessOptions: ref({
        extractionBackend: 'llm',
        llmModel: 'llm-a',
        llmMode: 'two_phase',
        extractModifiers: true,
      }),
    });
    const { controller: llmController, service: llmService } = createController({
      state: llmState,
    });

    await llmController.submitQuery();
    expect(llmService.processText).toHaveBeenCalledWith(
      expect.objectContaining({
        extractionBackend: 'llm',
        extractModifiers: true,
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    );

    const standardState = createState({
      queryText: ref('Patient had severe seizures since infancy.'),
      selectedModel: ref('m'),
      forceEndpointMode: ref('textProcess'),
      textProcessOptions: ref({
        extractionBackend: 'standard',
        extractModifiers: true,
      }),
    });
    const { controller: stdController, service: stdService } = createController({
      state: standardState,
    });

    await stdController.submitQuery();
    expect(stdService.processText.mock.calls[0][0]).not.toHaveProperty('extractModifiers');
  });

  it('cancelQuery drops the pending turn and gives the text back', async () => {
    const state = createState({ queryText: ref('Seizures'), selectedModel: ref('m') });
    const { controller, service, conversationStore } = createController({ state });
    conversationStore.queryHistory = [{ id: 'turn-1' }];
    service.queryHpo.mockImplementation(
      (_payload, { signal }) =>
        new Promise((_resolve, reject) => {
          signal.addEventListener('abort', () => reject({ type: 'CANCELED' }));
        })
    );

    const pending = controller.submitQuery();
    await Promise.resolve();
    expect(state.queryText.value).toBe('');
    controller.cancelQuery();
    await pending;

    expect(conversationStore.queryHistory).toEqual([]);
    expect(conversationStore.updateQueryResponse).not.toHaveBeenCalled();
    expect(state.queryText.value).toBe('Seizures');
    expect(state.isLoading.value).toBe(false);
  });

  it('records a failed request and gives the text back', async () => {
    const state = createState({ queryText: ref('Seizures'), selectedModel: ref('m') });
    const { controller, service, conversationStore } = createController({ state });
    const error = new Error('boom');
    service.queryHpo.mockRejectedValue(error);

    await controller.submitQuery();

    expect(conversationStore.updateQueryResponse).toHaveBeenCalledWith('turn-1', null, error);
    expect(state.queryText.value).toBe('Seizures');
  });

  it('uses the UI locale for PII rules when the query language is auto-detected', async () => {
    const state = createState({
      queryText: ref('Seizures'),
      selectedLanguage: ref(null),
      uiLocale: ref('de'),
    });
    const { controller, piiReviewFlow } = createController({ state });

    await controller.submitQuery();

    expect(piiReviewFlow.scanSubmissionForPii).toHaveBeenCalledWith(
      expect.objectContaining({ locale: 'de' })
    );
  });

  it('stops for PII review and clears autoSubmit from the URL', async () => {
    const state = createState({ queryText: ref('jane@example.org') });
    const { controller, service, router } = createController({
      state,
      piiFindings: true,
      routeQuery: { autoSubmit: 'true', model: 'm' },
    });

    await controller.submitQuery();

    expect(service.queryHpo).not.toHaveBeenCalled();
    expect(router.replace).toHaveBeenCalledWith({ query: { model: 'm' } });
  });

  it('forwards the selected finding IDs to the PII review flow', async () => {
    const { controller, piiReviewFlow } = createController();

    await controller.continueWithPiiRedaction(['a']);

    expect(piiReviewFlow.continueWithPiiRedaction).toHaveBeenCalledWith(
      expect.objectContaining({ selectedFindingIds: ['a'] })
    );
  });

  it('dispose cancels a pending auto-submit timer before it fires', async () => {
    const { controller, service } = createController({
      routeQuery: { text: 'Seizures' },
    });

    await controller.fetchAvailableModels();
    controller.dispose();
    await vi.advanceTimersByTimeAsync(500);

    expect(service.queryHpo).not.toHaveBeenCalled();
  });

  it('dispose prevents URL auto-submit when fetchAvailableModels resolves after unmount', async () => {
    let resolveConfig;
    const { controller, service } = createController({
      routeQuery: { text: 'Seizures' },
    });
    service.getConfigInfo.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveConfig = resolve;
        })
    );

    const pending = controller.fetchAvailableModels();
    controller.dispose();
    resolveConfig({
      available_embedding_models: [{ id: 'org/model-a' }],
      default_embedding_model: 'org/model-a',
    });
    await pending;
    await vi.advanceTimersByTimeAsync(500);

    expect(service.queryHpo).not.toHaveBeenCalled();
  });

  it('cancelQuery clears a pending auto-submit timer', async () => {
    const { controller, service } = createController({
      routeQuery: { text: 'Seizures' },
    });

    await controller.fetchAvailableModels();
    controller.cancelQuery();
    await vi.advanceTimersByTimeAsync(500);

    expect(service.queryHpo).not.toHaveBeenCalled();
  });

  it('aborts submitQuery if the session resets while async PII scanning is in flight', async () => {
    let resolveScan;
    const state = createState({ queryText: ref('Seizures'), selectedModel: ref('m') });
    const { controller, conversationStore, piiReviewFlow, service } = createController({ state });
    piiReviewFlow.scanSubmissionForPii.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveScan = resolve;
        })
    );

    const pending = controller.submitQuery();
    conversationStore.sessionResetCount += 1;
    resolveScan({ needsReview: false, scanResult: { summary: { high: {}, review: {} } } });
    await pending;

    expect(conversationStore.addQuery).not.toHaveBeenCalled();
    expect(service.queryHpo).not.toHaveBeenCalled();
  });

  it('aborts submitQuery if disposed while async PII scanning is in flight', async () => {
    let resolveScan;
    const state = createState({ queryText: ref('Seizures'), selectedModel: ref('m') });
    const { controller, conversationStore, piiReviewFlow, service } = createController({ state });
    piiReviewFlow.scanSubmissionForPii.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveScan = resolve;
        })
    );

    const pending = controller.submitQuery();
    controller.dispose();
    resolveScan({ needsReview: false, scanResult: { summary: { high: {}, review: {} } } });
    await pending;

    expect(conversationStore.addQuery).not.toHaveBeenCalled();
    expect(service.queryHpo).not.toHaveBeenCalled();
  });
});
