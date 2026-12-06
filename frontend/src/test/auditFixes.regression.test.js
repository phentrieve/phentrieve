import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import { createApp } from 'vue';
import { mount, flushPromises } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import piniaPluginPersistedstate from 'pinia-plugin-persistedstate';
import en from '../locales/en.json';
import { useConversationStore } from '../stores/conversation';
import { useFullTextCurationStore } from '../stores/fullTextCuration';
import { useAuthStore } from '../stores/auth';
import { usePiiReviewFlow } from '../composables/usePiiReviewFlow';
import { scanPii } from '../pii';
import ResultsDisplay from '../components/ResultsDisplay.vue';
import VerifyEmailView from '../views/VerifyEmailView.vue';
import AuthService from '../services/AuthService';

vi.mock('vue-router', () => ({
  useRoute: () => ({ query: { token: 'verify-tok-123' } }),
}));

const vuetify = createVuetify({ components, directives });
const i18n = createI18n({ legacy: false, locale: 'en', messages: { en } });

function installPersistedPinia() {
  const pinia = createPinia();
  pinia.use(piniaPluginPersistedstate);
  createApp({}).use(pinia);
  setActivePinia(pinia);
  return pinia;
}

describe('Audit fixes frontend regressions', () => {
  let pinia;

  beforeEach(() => {
    localStorage.clear();
    pinia = installPersistedPinia();
  });

  afterEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it('T4 & A30: strips raw clinical text and undoStack from localStorage and prunes evicted turns', () => {
    const conv = useConversationStore();
    const curation = useFullTextCurationStore();

    const firstId = conv.addQuery({
      query: 'Patient John Smith has recurrent seizures',
      redactedQuery: 'Patient [REDACTED] has recurrent seizures',
      type: 'textProcess',
      response: {
        processed_chunks: [{ chunk_id: 1, text: 'Secret clinical note sentence' }],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            evidence_text: 'Secret evidence snippet',
            text_attributions: [
              { chunk_id: 1, start_char: 0, end_char: 8, matched_text_in_chunk: 'seizures' },
            ],
          },
        ],
      },
    });
    curation.seedTurn(firstId, [
      {
        id: 'a1',
        hpoId: 'HP:0001250',
        label: 'Seizure',
        text: 'Secret span',
        spanText: 'Secret span',
      },
    ]);
    curation.removeAnnotation(firstId, 'a1');
    conv.$persist();
    curation.$persist();

    const persistedConv = localStorage.getItem('phentrieve-conversation');
    expect(persistedConv).not.toContain('Secret clinical note sentence');
    expect(persistedConv).not.toContain('Secret evidence snippet');

    const persistedCuration = localStorage.getItem('phentrieve-fulltext-curation');
    expect(persistedCuration).not.toContain('Secret span');
    const persistedTurns = JSON.parse(persistedCuration).turns;
    expect(Reflect.get(persistedTurns, firstId).undoStack).toEqual([]);

    // Adding beyond maxHistoryLength prunes evicted turn from curation store
    conv.setMaxHistoryLength(1);
    conv.addQuery({ query: 'second', redactedQuery: 'second' });
    expect(Reflect.get(curation.turns, firstId)).toBeUndefined();
  });

  it('T4: redacts unticked PII findings in durable history even when sent unredacted', async () => {
    const flow = usePiiReviewFlow();
    const scan = await flow.scanSubmissionForPii({
      text: 'Email john@example.com with seizures',
      locale: 'en',
    });
    expect(scan.needsReview).toBe(true);

    let captured = null;
    await flow.continueWithPiiRedaction({
      selectedFindingIds: [], // user unticked the finding
      submitQueryText: async (payload) => {
        captured = payload;
      },
    });

    expect(captured.currentQuery).toContain('john@example.com');
    expect(captured.redactedQueryForHistory).not.toContain('john@example.com');
  });

  it('T5: detects valid French NIR, Dutch BSN, and Spanish DNI/NIE formats', () => {
    const fr = scanPii('NIR: 1 85 05 78 006 084 36', { locale: 'fr' });
    expect(fr.summary.high.national_identifier).toBe(1);

    const frCorsica = scanPii('NIR: 185052A00608436', { locale: 'fr' });
    expect(frCorsica.summary.high.national_identifier).toBe(1);

    const nlCompact = scanPii('BSN123456782', { locale: 'nl' });
    expect(nlCompact.summary.high.national_identifier).toBe(1);

    const nlDotted = scanPii('BSN: 1234.56.782', { locale: 'nl' });
    expect(nlDotted.summary.high.national_identifier).toBe(1);

    const esCompact = scanPii('DNI12345678Z', { locale: 'es' });
    expect(esCompact.summary.high.national_identifier).toBe(1);

    const esHyphen = scanPii('DNI: 12345678-Z', { locale: 'es' });
    expect(esHyphen.summary.high.national_identifier).toBe(1);
  });

  it('T8: preserves negated assertion status when adding single-query result to collection', async () => {
    const wrapper = mount(ResultsDisplay, {
      props: {
        resultType: 'query',
        responseData: {
          query_assertion_status: 'negated',
          results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
        },
        collectedPhenotypes: [],
      },
      global: { plugins: [vuetify, i18n] },
    });

    wrapper.vm.addToCollection(
      { hpo_id: 'HP:0001250', label: 'Seizure' },
      wrapper.props('responseData').query_assertion_status
    );
    const emitted = wrapper.emitted('add-to-collection');
    expect(emitted).toBeTruthy();
    expect(emitted[0][0].assertion_status).toBe('negated');
  });

  it('T18c: VerifyEmailView keeps success state when post-verify session refresh returns 401', async () => {
    const authStore = useAuthStore();
    authStore.setSession('pre-verify-token', { email: 'u@example.com', is_verified: false });
    vi.spyOn(AuthService, 'verify').mockResolvedValueOnce({ message: 'ok' });
    vi.spyOn(AuthService, 'me').mockRejectedValueOnce(new Error('401 revoked'));

    const wrapper = mount(VerifyEmailView, {
      global: {
        plugins: [pinia, vuetify, i18n],
        stubs: { VBtn: true, 'v-container': { template: '<div><slot /></div>' } },
      },
    });
    await flushPromises();

    expect(wrapper.findComponent(components.VAlert).props('type')).toBe('success');
    expect(authStore.isAuthenticated).toBe(false);
  });

  it('A28: logout clears clinical conversation and phenotype collection stores', async () => {
    const conv = useConversationStore();
    const authStore = useAuthStore();
    conv.addQuery({ query: 'seizures', redactedQuery: 'seizures' });
    conv.addPhenotype({ hpo_id: 'HP:0001250', label: 'Seizure' });
    vi.spyOn(AuthService, 'logout').mockResolvedValueOnce({ message: 'Signed out.' });

    await authStore.logout();

    expect(conv.queryHistory).toEqual([]);
    expect(conv.collectedPhenotypes).toEqual([]);
  });

  it('Round-2 T4: strips query_assertion_details, chunk assertion_details, chunk_text, and modifier evidence from localStorage', () => {
    const conv = useConversationStore();
    conv.addQuery({
      query: 'no seizures in John SecretPatient',
      redactedQuery: 'no seizures in [REDACTED]',
      type: 'textProcess',
      response: {
        query_text_received: 'no seizures in John SecretPatient',
        query_assertion_details: {
          negated_scopes: ['no: seizures in John SecretPatient'],
        },
        processed_chunks: [
          {
            chunk_id: 1,
            text: 'Secret chunk text',
            assertion_details: {
              negated_concepts: ['German negation term found in: SecretPatient'],
            },
          },
        ],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            text_attributions: [
              {
                chunk_id: 1,
                chunk_text: 'Verbatim chunk_text leak',
                matched_text_in_chunk: 'Verbatim match leak',
              },
            ],
            modifiers: [
              {
                hpo_id: 'HP:0012828',
                label: 'Severe',
                evidence_text: 'Verbatim modifier evidence leak',
                qualifier_surface_text: 'severe SecretPatient',
              },
            ],
          },
        ],
      },
    });
    conv.$persist();

    const persisted = localStorage.getItem('phentrieve-conversation');
    expect(persisted).not.toContain('SecretPatient');
    expect(persisted).not.toContain('Verbatim chunk_text leak');
    expect(persisted).not.toContain('Verbatim match leak');
    expect(persisted).not.toContain('Verbatim modifier evidence leak');
  });

  it('Round-2 T5: detects French 13/15-digit NIR followed by age digits, 3-3-3 NL BSN, and dotted ES DNI', () => {
    const fr13WithAge = scanPii('NIR: 1850578006084 - 5 ans', { locale: 'fr' });
    expect(fr13WithAge.summary.high.national_identifier).toBe(1);

    const fr15WithAge = scanPii('NIR: 185057800608436 - 5 ans', { locale: 'fr' });
    expect(fr15WithAge.summary.high.national_identifier).toBe(1);

    const nl333 = scanPii('BSN: 123.456.782', { locale: 'nl' });
    expect(nl333.summary.high.national_identifier).toBe(1);

    const esDotted = scanPii('DNI: 12.345.678-Z', { locale: 'es' });
    expect(esDotted.summary.high.national_identifier).toBe(1);
  });

  it('Round-2 A29: superseded submission abort does not clear isLoading or clobber queryText', async () => {
    const { ref } = await import('vue');
    const { useQueryInterfaceController } =
      await import('../composables/useQueryInterfaceController');

    let resolveSecond;
    let callCount = 0;
    const mockService = {
      queryHpo: vi.fn((_payload, opts) => {
        callCount += 1;
        if (callCount === 1) {
          return new Promise((_resolve, reject) => {
            opts.signal.addEventListener('abort', () => reject({ type: 'CANCELED' }));
          });
        }
        return new Promise((resolve) => {
          resolveSecond = resolve;
        });
      }),
    };

    const state = {
      queryText: ref('first query'),
      isLoading: ref(false),
      shouldScrollToTop: ref(false),
      userHasScrolled: ref(false),
      isTextProcessModeActive: ref(false),
      selectedLanguage: ref('en'),
      selectedModel: ref('default'),
      numResults: ref(5),
      similarityThreshold: ref(0.5),
      includeDetails: ref(false),
      textProcessOptions: ref({}),
      expandedUserNotes: ref({}),
      chunkingStrategy: ref('simple'),
      windowSize: ref(3),
      stepSize: ref(1),
      splitThreshold: ref(0.5),
      minSegmentLength: ref(2),
      semanticModelForChunking: ref(''),
      retrievalModelForTextProcess: ref(''),
      chunkRetrievalThreshold: ref(0.5),
      numResultsPerChunk: ref(5),
      noAssertionDetectionForTextProcess: ref(false),
      assertionPreferenceForTextProcess: ref('dependency'),
      aggregatedTermConfidence: ref(0.5),
      topTermPerChunkForAggregation: ref(false),
    };

    const controller = useQueryInterfaceController({
      state,
      conversationStore: useConversationStore(),
      service: mockService,
      piiReviewFlow: {
        scanSubmissionForPii: () => ({ needsReview: false, scanResult: { findings: [] } }),
      },
      route: { query: {} },
      router: { replace: vi.fn() },
      logService: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
    });

    const p1 = controller.submitQuery();
    state.queryText.value = 'second query';
    const p2 = controller.submitQuery();

    await p1;
    // While request 2 is still in flight, loading MUST stay true and queryText MUST stay empty
    expect(state.isLoading.value).toBe(true);
    expect(state.queryText.value).toBe('');

    resolveSecond({ results: [] });
    await p2;
    expect(state.isLoading.value).toBe(false);
  });

  it('Round-3: fullTextCuration store shares memoized coloured layout between curator and receipt', async () => {
    const { useFullTextCuration } = await import('../composables/useFullTextCuration');
    const FullTextResponseReceipt = (await import('../components/FullTextResponseReceipt.vue'))
      .default;

    const note = 'Patient had seizures and ataxia.';
    const item = {
      id: 'shared-layout-turn',
      query: note,
      response: {
        processed_chunks: [{ chunk_id: 1, text: note }],
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            status: 'present',
            confidence: 0.9,
            text_attributions: [{ chunk_id: 1, start_char: 12, end_char: 20 }],
          },
        ],
      },
    };

    const curationStore = useFullTextCurationStore();
    const curator = useFullTextCuration(item.id);
    curator.ensureSeeded(item, note);

    const firstLayout = curationStore.getColouredLayout(item.id, note);
    const secondLayout = curationStore.getColouredLayout(item.id, note);
    // Exact object identity proves the receipt reuses the curator's cached pass.
    expect(secondLayout).toBe(firstLayout);
    expect(curator.colourSlots.value).toBe(firstLayout.colourSlots);

    const wrapper = mount(FullTextResponseReceipt, {
      props: { item, noteText: note, collectedPhenotypes: [] },
      global: { plugins: [pinia, vuetify, i18n] },
    });
    expect(wrapper.findAll('[data-testid="full-text-response-phenotype"]')).toHaveLength(1);

    // Mutating annotations invalidates the cached layout cleanly.
    const annId = curationStore.annotationsForTurn(item.id)[0].id;
    curationStore.removeAnnotation(item.id, annId);
    const updatedLayout = curationStore.getColouredLayout(item.id, note);
    expect(updatedLayout).not.toBe(firstLayout);

    // Dropping the turn evicts its cached layout too.
    curationStore.dropTurn(item.id);
    expect(curationStore.annotationsForTurn(item.id)).toEqual([]);
  });

  it('Round-4: strips nested spans[].text and modifiers[].evidence_text on persist and preserves seeded curations across reload', async () => {
    const { seedAnnotationsFromResponse, buildSegmentsFromAnnotations } =
      await import('../composables/useUserNoteAnnotations');
    const FullTextNoteCurator = (await import('../components/FullTextNoteCurator.vue')).default;
    const FullTextResponseReceipt = (await import('../components/FullTextResponseReceipt.vue'))
      .default;

    const note = 'Patient Jane Doe has severe seizures and ataxia.';
    const response = {
      processed_chunks: [{ chunk_id: 1, text: note }],
      aggregated_hpo_terms: [
        {
          hpo_id: 'HP:0001250',
          name: 'Seizure',
          status: 'present',
          confidence: 0.92,
          text_attributions: [
            { chunk_id: 1, start_char: 28, end_char: 36, matched_text_in_chunk: 'seizures' },
          ],
          modifiers: [
            {
              term_id: 'HP:0012828',
              label: 'Severe',
              evidence_text: 'severe seizures in Jane Doe',
              qualifier_surface_text: 'severe',
            },
          ],
        },
        {
          hpo_id: 'HP:0001251',
          name: 'Ataxia',
          status: 'present',
          confidence: 0.88,
          text_attributions: [
            { chunk_id: 1, start_char: 41, end_char: 47, matched_text_in_chunk: 'ataxia' },
          ],
        },
      ],
    };

    const turnId = 'reload-curation-turn';
    const curation = useFullTextCurationStore();
    curation.seedTurn(turnId, seedAnnotationsFromResponse({ note, response }));

    // User removes Seizure and manually adds Hypotonia referencing sensitive note text.
    const seizureAnn = curation.annotationsForTurn(turnId).find((a) => a.hpoId === 'HP:0001250');
    curation.removeAnnotation(turnId, seizureAnn.id);
    curation.addManual(
      turnId,
      { start: 8, end: 16, text: 'Jane Doe' },
      { hpoId: 'HP:0001252', label: 'Hypotonia', status: 'affirmed' }
    );
    curation.$persist();

    const persistedRaw = localStorage.getItem('phentrieve-fulltext-curation');
    expect(persistedRaw).not.toContain('Jane Doe');
    expect(persistedRaw).not.toContain('seizures');
    expect(persistedRaw).not.toContain('ataxia');
    expect(persistedRaw).not.toContain('severe seizures');
    const persistedTurn = Reflect.get(JSON.parse(persistedRaw).turns, turnId);
    expect(persistedTurn.seeded).toBe(true);
    expect(persistedTurn.undoStack).toEqual([]);

    // Simulate a full page reload with a fresh Pinia instance hydrating from localStorage.
    const reloadedPinia = installPersistedPinia();
    const reloadedCuration = useFullTextCurationStore();
    expect(reloadedCuration.isSeeded(turnId)).toBe(true);

    // Stale spans must degrade cleanly to plain text against '[redacted]'.
    const redactedNote = '[redacted]';
    const segmentsAfterReload = buildSegmentsFromAnnotations(
      redactedNote,
      reloadedCuration.annotationsForTurn(turnId)
    );
    expect(segmentsAfterReload).toEqual([
      { key: 'plain-note', text: redactedNote, highlighted: false },
    ]);

    // Mounting curator and receipt side-by-side must NOT re-seed or wipe user edits.
    const reloadedItem = { id: turnId, query: redactedNote, response };
    const curatorWrapper = mount(FullTextNoteCurator, {
      props: { item: reloadedItem, noteText: redactedNote, expanded: true },
      global: { plugins: [reloadedPinia, vuetify, i18n] },
    });
    const receiptWrapper = mount(FullTextResponseReceipt, {
      props: { item: reloadedItem, noteText: redactedNote, collectedPhenotypes: [] },
      global: { plugins: [reloadedPinia, vuetify, i18n] },
    });

    const survivingIds = reloadedCuration.annotationsForTurn(turnId).map((a) => a.hpoId);
    expect(survivingIds).toEqual(['HP:0001251', 'HP:0001252']);
    expect(receiptWrapper.findAll('[data-testid="full-text-response-phenotype"]')).toHaveLength(2);
    expect(receiptWrapper.text()).toContain('Ataxia');
    expect(receiptWrapper.text()).toContain('Hypotonia');
    expect(receiptWrapper.text()).not.toContain('Seizure');

    curatorWrapper.unmount();
    receiptWrapper.unmount();
  });

  it('proactively refreshes an expiring JWT before processText and clears it on refresh failure', async () => {
    const axios = (await import('axios')).default;
    const { clearAccessToken, getAccessToken, isAccessTokenExpiringSoon, setAccessToken } =
      await import('../services/authToken');
    const PhentrieveService = (await import('../services/PhentrieveService')).default;

    const makeJwt = (expSeconds) => {
      const payload = btoa(JSON.stringify({ exp: expSeconds }))
        .replace(/\+/g, '-')
        .replace(/\//g, '_')
        .replace(/=+$/, '');
      return `eyJhbGciOiJIUzI1NiJ9.${payload}.sig`;
    };

    const nowSec = Math.floor(Date.now() / 1000);
    const expiredJwt = makeJwt(nowSec - 10);
    const freshJwt = makeJwt(nowSec + 600);

    expect(isAccessTokenExpiringSoon(expiredJwt)).toBe(true);
    expect(isAccessTokenExpiringSoon(freshJwt)).toBe(false);
    expect(isAccessTokenExpiringSoon('non-jwt-dummy')).toBe(false);

    // 1. Expiring JWT triggers /auth/refresh and sends the new token on /text/process.
    setAccessToken(expiredJwt);
    const postSpy = vi
      .spyOn(axios, 'post')
      .mockResolvedValueOnce({ data: { access_token: freshJwt } })
      .mockResolvedValueOnce({ status: 200, headers: {}, data: { aggregated_hpo_terms: [] } });

    await PhentrieveService.processText({ text: 'Seizures.', extractionBackend: 'llm' });

    expect(postSpy).toHaveBeenCalledTimes(2);
    expect(postSpy.mock.calls[0][0]).toContain('/auth/refresh');
    expect(postSpy.mock.calls[1][0]).toContain('/text/process');
    expect(postSpy.mock.calls[1][2].headers.Authorization).toBe(`Bearer ${freshJwt}`);
    expect(getAccessToken()).toBe(freshJwt);

    // 2. When refresh fails for an expired JWT, the stale token is cleared before fallback.
    postSpy.mockReset();
    setAccessToken(expiredJwt);
    postSpy
      .mockRejectedValueOnce(new Error('401 refresh failed'))
      .mockResolvedValueOnce({ status: 200, headers: {}, data: { aggregated_hpo_terms: [] } });

    await PhentrieveService.processText({ text: 'Ataxia.', extractionBackend: 'standard' });

    expect(getAccessToken()).toBe(null);
    expect(postSpy.mock.calls[1][2].headers.Authorization).toBeUndefined();
    clearAccessToken();
  });
});
