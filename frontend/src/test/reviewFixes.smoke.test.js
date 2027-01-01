import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import { createApp } from 'vue';
import { mount, flushPromises } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import { routeLocationKey, routerKey } from 'vue-router';
import piniaPluginPersistedstate from 'pinia-plugin-persistedstate';
import axios from 'axios';
import en from '../locales/en.json';
import de from '../locales/de.json';

import { usePhenotypeCollection } from '../composables/usePhenotypeCollection';
import { isAffirmed, normalizeAssertionStatus } from '../utils/assertion';
import {
  buildSegmentsFromAnnotations,
  computeSelectionOffsets,
  deriveFindingsFromAnnotations,
} from '../composables/useUserNoteAnnotations';
import { useConversationStore } from '../stores/conversation';
import { useFullTextCurationStore } from '../stores/fullTextCuration';
import { useAuthStore } from '../stores/auth';
import { refreshAccessToken } from '../services/tokenRefresh';
import PhentrieveService from '../services/PhentrieveService';
import AuthService from '../services/AuthService';
import FullTextNoteCurator from '../components/FullTextNoteCurator.vue';
import HpoTermPickerDialog from '../components/HpoTermPickerDialog.vue';
import AnnotationActionPopover from '../components/AnnotationActionPopover.vue';
import ResultsDisplay from '../components/ResultsDisplay.vue';
import PhenotypeCollectionPanel from '../components/PhenotypeCollectionPanel.vue';
import ResultItem from '../components/ResultItem.vue';
import AccountButton from '../components/auth/AccountButton.vue';
import QueryInterface from '../components/QueryInterface.vue';
import TutorialOverlay from '../components/TutorialOverlay.vue';
import { tutorialService } from '../services/tutorialService';
import i18nSingleton, { loadLocale } from '../i18n';

const vuetify = createVuetify({ components, directives });
const i18n = createI18n({ legacy: false, locale: 'en', messages: { en, de }, missing: () => '' });

function installPersistedPinia() {
  const pinia = createPinia();
  pinia.use(piniaPluginPersistedstate);
  createApp({}).use(pinia);
  setActivePinia(pinia);
  return pinia;
}

describe('Review remediation smoke tests', () => {
  let pinia;

  beforeEach(() => {
    localStorage.clear();
    pinia = installPersistedPinia();
  });

  afterEach(() => {
    localStorage.clear();
    document.body.innerHTML = '';
    vi.restoreAllMocks();
    i18n.global.locale.value = 'en';
  });

  describe('F-04: Change term preserves negated assertion and user toggle', () => {
    it('keeps negated assertion on Change term even when requery returns affirmed', async () => {
      vi.spyOn(PhentrieveService, 'queryHpo').mockResolvedValue({
        query_assertion_status: 'affirmed',
        results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
      });

      const PopoverStub = {
        name: 'AnnotationActionPopover',
        props: [
          'visible',
          'target',
          'mode',
          'canRevert',
          'selectedText',
          'annotations',
          'activeAnnotationId',
        ],
        emits: [
          'update:visible',
          'close',
          'select-annotation',
          'change-term',
          'remove-annotation',
          'add-to-collection',
          'annotate-selection',
          'revert',
        ],
        template: '<div />',
      };
      const DialogStub = {
        name: 'HpoTermPickerDialog',
        props: ['modelValue', 'mode', 'spanText', 'candidates', 'loading', 'error', 'assertion'],
        emits: ['update:modelValue', 'requery', 'submit', 'cancel'],
        template: '<div />',
      };

      const item = {
        id: 'f04-turn',
        response: {
          processed_chunks: [{ chunk_id: 1, text: 'No microcephaly noted.' }],
          aggregated_hpo_terms: [
            {
              hpo_id: 'HP:0000252',
              name: 'Microcephaly',
              status: 'absent',
              text_attributions: [
                { chunk_id: 1, start_char: 3, end_char: 15, matched_text_in_chunk: 'microcephaly' },
              ],
            },
          ],
        },
      };

      const wrapper = mount(FullTextNoteCurator, {
        props: { item, noteText: 'No microcephaly noted.', expanded: true },
        global: {
          plugins: [pinia, vuetify, i18n],
          stubs: { AnnotationActionPopover: PopoverStub, HpoTermPickerDialog: DialogStub },
        },
      });

      const annId = useFullTextCurationStore().annotationsForTurn('f04-turn')[0].id;
      await wrapper.findComponent({ name: 'FullTextWorkspace' }).vm.$emit('span-activate', {
        annotationIds: [annId],
        termIds: ['HP:0000252'],
        rect: null,
        text: 'microcephaly',
      });
      await wrapper.findComponent({ name: 'AnnotationActionPopover' }).vm.$emit('change-term');
      await flushPromises();

      const dlg = wrapper.findComponent({ name: 'HpoTermPickerDialog' });
      expect(dlg.props('assertion')).toBe('negated');

      // Typing a requery must not clobber the negated assertion either.
      await dlg.vm.$emit('requery', 'seizure');
      await flushPromises();
      expect(dlg.props('assertion')).toBe('negated');
    });

    it('guards props.assertion watcher once user clicks Affirmed/Negated until reopen', async () => {
      const wrapper = mount(HpoTermPickerDialog, {
        attachTo: document.body,
        props: {
          modelValue: true,
          mode: 'add',
          spanText: 'seizure',
          assertion: 'affirmed',
          candidates: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
        },
        global: { plugins: [vuetify, i18n] },
      });
      await wrapper.vm.$nextTick();

      document.querySelector('[data-testid="hpo-picker-negated"]').click();
      await wrapper.vm.$nextTick();

      // Late prop update should not override user choice
      await wrapper.setProps({ assertion: 'affirmed' });
      document.querySelector('[data-testid="hpo-candidate"]').click();
      await wrapper.vm.$nextTick();
      document.querySelector('[data-testid="hpo-picker-submit"]').click();
      await wrapper.vm.$nextTick();

      expect(wrapper.emitted('submit')[0][0].assertion).toBe('negated');

      // Closing and reopening resets userTouchedAssertion so incoming prop applies
      await wrapper.setProps({ modelValue: false });
      await wrapper.setProps({ modelValue: true, assertion: 'affirmed' });
      expect(
        document.querySelector('[data-testid="hpo-picker-affirmed"]').getAttribute('aria-pressed')
      ).toBe('true');
      wrapper.unmount();
    });
  });

  describe('F-05: Assertion status normalization, presentIds, Phenopacket export', () => {
    it('normalizes assertion statuses and fails closed in Phenopacket export', () => {
      expect(isAffirmed(undefined)).toBe(true);
      expect(isAffirmed('present')).toBe(true);
      expect(isAffirmed('unknown')).toBe(false);
      expect(normalizeAssertionStatus('normal')).toBe('negated');
      expect(normalizeAssertionStatus('possible')).toBe('uncertain');
      expect(normalizeAssertionStatus('unknown')).toBe('unknown');
      expect(normalizeAssertionStatus('confirmed')).toBe('affirmed');

      const store = useConversationStore();
      store.addPhenotype({ hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'affirmed' });
      store.addPhenotype({ hpo_id: 'HP:0001249', label: 'ID', assertion_status: 'normal' });
      store.addPhenotype({
        hpo_id: 'HP:0001252',
        label: 'Hypotonia',
        assertion_status: 'uncertain',
      });
      store.addPhenotype({ hpo_id: 'HP:0002650', label: 'Scoliosis', assertion_status: 'unknown' });

      // toggleAssertionStatus uses isExcluded, so 'normal' toggles to 'affirmed'
      store.toggleAssertionStatus(1);
      expect(store.collectedPhenotypes[1].assertion_status).toBe('affirmed');
      store.toggleAssertionStatus(1);
      expect(store.collectedPhenotypes[1].assertion_status).toBe('negated');

      const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock');
      vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
      let exportedJson = null;
      const origBlob = globalThis.Blob;
      vi.spyOn(globalThis, 'Blob').mockImplementation(function MockBlob(parts, opts) {
        exportedJson = JSON.parse(parts[0]);
        return new origBlob(parts, opts);
      });

      const { exportAsPhenopacket } = usePhenotypeCollection();
      exportAsPhenopacket();

      expect(createObjectURL).toHaveBeenCalled();
      expect(exportedJson.phenotypicFeatures.map((f) => [f.type.id, f.excluded])).toEqual([
        ['HP:0001250', false],
        ['HP:0001249', true],
      ]);
    });

    it('renders normalized assertion statuses in ResultsDisplay and PhenotypeCollectionPanel', () => {
      const resultsWrapper = mount(ResultsDisplay, {
        props: {
          resultType: 'query',
          responseData: {
            query_assertion_status: 'uncertain',
            results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.8 }],
          },
        },
        global: { plugins: [pinia, vuetify, i18n], stubs: { ResultItem: true } },
      });
      expect(resultsWrapper.text()).toContain('Uncertain');

      resultsWrapper.vm.addToCollection({ hpo_id: 'HP:0001250', label: 'Seizure' }, 'uncertain');
      resultsWrapper.vm.addToCollection({ hpo_id: 'HP:0001251', label: 'Ataxia' }, 'unknown');
      expect(resultsWrapper.emitted('add-to-collection')[0][0].assertion_status).toBe('uncertain');
      expect(resultsWrapper.emitted('add-to-collection')[1][0].assertion_status).toBe('unknown');

      const panelWrapper = mount(PhenotypeCollectionPanel, {
        props: {
          panelOpen: true,
          phenotypes: [
            { hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'affirmed' },
            { hpo_id: 'HP:0001252', label: 'Hypotonia', assertion_status: 'uncertain' },
            { hpo_id: 'HP:0002650', label: 'Scoliosis', assertion_status: 'unknown' },
            { hpo_id: 'HP:0001249', label: 'ID', assertion_status: 'absent' },
          ],
        },
        global: {
          plugins: [pinia, vuetify, i18n],
          stubs: {
            'v-navigation-drawer': {
              template: '<div><slot /><slot name="append" /></div>',
            },
          },
        },
      });
      expect(panelWrapper.vm.presentIds).toEqual(['HP:0001250']);
      expect(panelWrapper.text()).toContain('Uncertain');
      expect(panelWrapper.text()).toContain('Unknown');
    });
  });

  describe('F-27: Curation status override, adjacent spans, multi-annotation switcher, PII offsets', () => {
    it('updates derived finding status when a manual annotation overrides an auto one', () => {
      const findings = deriveFindingsFromAnnotations([
        {
          id: 'a1',
          hpoId: 'HP:0001250',
          label: 'Seizure',
          status: 'affirmed',
          origin: 'auto',
          spans: [],
        },
        {
          id: 'm1',
          hpoId: 'HP:0001250',
          label: 'Seizure',
          status: 'negated',
          origin: 'manual',
          spans: [],
        },
      ]);
      expect(findings).toHaveLength(1);
      expect(findings[0].origin).toBe('manual');
      expect(findings[0].status).toBe('negated');
    });

    it('does not merge adjacent non-overlapping spans', () => {
      const note = 'seizureataxia';
      const segs = buildSegmentsFromAnnotations(note, [
        {
          id: 'a1',
          hpoId: 'HP:1',
          label: 'Seizure',
          status: 'affirmed',
          origin: 'auto',
          spans: [{ start: 0, end: 7, text: 'seizure' }],
        },
        {
          id: 'a2',
          hpoId: 'HP:2',
          label: 'Ataxia',
          status: 'affirmed',
          origin: 'auto',
          spans: [{ start: 7, end: 13, text: 'ataxia' }],
        },
      ]);
      const marks = segs.filter((s) => s.highlighted);
      expect(marks).toHaveLength(2);
      expect(marks.map((m) => m.text)).toEqual(['seizure', 'ataxia']);
    });

    it('renders compact switcher in AnnotationActionPopover only when multiple annotations exist', async () => {
      const VMenuStub = { name: 'VMenu', template: '<div><slot /></div>' };
      const single = mount(AnnotationActionPopover, {
        props: {
          visible: true,
          annotations: [{ id: 'a1', hpoId: 'HP:1', label: 'A' }],
          activeAnnotationId: 'a1',
        },
        global: { plugins: [vuetify, i18n], stubs: { VMenu: VMenuStub } },
      });
      expect(single.find('[data-testid="annotation-switcher"]').exists()).toBe(false);

      const multi = mount(AnnotationActionPopover, {
        props: {
          visible: true,
          annotations: [
            { id: 'a1', hpoId: 'HP:1', label: 'A' },
            { id: 'a2', hpoId: 'HP:2', label: 'B' },
          ],
          activeAnnotationId: 'a1',
        },
        global: { plugins: [vuetify, i18n], stubs: { VMenu: VMenuStub } },
      });
      expect(multi.find('[data-testid="annotation-switcher"]').exists()).toBe(true);
      await multi.get('[data-testid="annotation-switcher-item-a2"]').trigger('click');
      expect(multi.emitted('select-annotation')).toEqual([['a2']]);
    });

    it('keeps submittedQuerySessionOnly for live offsets and strips it from localStorage', () => {
      const conv = useConversationStore();
      conv.addQuery({
        query: 'Email jane@example.org has seizures',
        submittedQuerySessionOnly: 'Email jane@example.org has seizures',
        redactedQuery: 'Email [REDACTED_EMAIL] has seizures',
        type: 'textProcess',
      });
      conv.$persist();

      const persisted = localStorage.getItem('phentrieve-conversation');
      expect(persisted).not.toContain('jane@example.org');
      expect(JSON.parse(persisted).queryHistory[0]).not.toHaveProperty('submittedQuerySessionOnly');
    });
  });

  describe('F-28: Strip modifiers[].segments PHI from localStorage', () => {
    it('strips modifiers[].segments from both fullTextCuration and conversation localStorage', () => {
      const conv = useConversationStore();
      const curation = useFullTextCurationStore();

      const modifiers = [
        {
          term_id: 'HP:0012828',
          label: 'Severe',
          segments: [{ start: 0, end: 17, text: 'severe JaneSecret' }],
        },
      ];

      conv.addPhenotype({
        hpo_id: 'HP:0001250',
        label: 'Seizure',
        assertion_status: 'affirmed',
        modifiers,
      });
      const turnId = conv.addQuery({
        query: 'note',
        redactedQuery: '[redacted]',
        type: 'textProcess',
        response: {
          aggregated_hpo_terms: [{ hpo_id: 'HP:0001250', name: 'Seizure', modifiers }],
        },
      });
      curation.seedTurn(turnId, [
        {
          id: 'a1',
          hpoId: 'HP:0001250',
          label: 'Seizure',
          status: 'affirmed',
          spans: [],
          modifiers,
        },
      ]);

      conv.$persist();
      curation.$persist();

      expect(localStorage.getItem('phentrieve-conversation')).not.toContain('JaneSecret');
      expect(localStorage.getItem('phentrieve-fulltext-curation')).not.toContain('JaneSecret');
    });
  });

  describe('F-33(FE): Error alert, keyboard listbox, refresh timeout/401, selection, a11y, i18n', () => {
    it('shows error alert on requery failure and supports keyboard navigation on candidates', async () => {
      const wrapper = mount(HpoTermPickerDialog, {
        attachTo: document.body,
        props: {
          modelValue: true,
          mode: 'replace',
          spanText: 'seizure',
          error: true,
          candidates: [],
        },
        global: { plugins: [vuetify, i18n] },
      });
      await wrapper.vm.$nextTick();

      const alert = document.querySelector('[data-testid="hpo-picker-error"]');
      expect(alert).not.toBeNull();
      expect(alert.getAttribute('role')).toBe('alert');

      await wrapper.setProps({
        error: false,
        candidates: [
          { hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 },
          { hpo_id: 'HP:0001251', label: 'Ataxia', similarity: 0.8 },
        ],
      });
      await wrapper.vm.$nextTick();

      const items = document.querySelectorAll('[data-testid="hpo-candidate"]');
      expect(items[0].getAttribute('tabindex')).toBe('0');
      items[0].focus();
      items[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
      expect(document.activeElement).toBe(items[1]);
      items[1].dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      await wrapper.vm.$nextTick();
      expect(items[1].getAttribute('aria-selected')).toBe('true');
      wrapper.unmount();
    });

    it('passes 15s timeout on token refresh and clears authStore on 401', async () => {
      const authStore = useAuthStore();
      authStore.setSession('tok', { email: 'u@example.com', is_verified: true });
      const postSpy = vi.spyOn(axios, 'post').mockRejectedValueOnce({
        response: { status: 401 },
      });

      await expect(refreshAccessToken()).rejects.toBeTruthy();
      expect(postSpy).toHaveBeenCalledWith(
        expect.stringContaining('/auth/refresh'),
        null,
        expect.objectContaining({ timeout: 15000 })
      );
      expect(authStore.isAuthenticated).toBe(false);
    });

    it('shows inline confirmation and error feedback in AccountButton on resendVerification', async () => {
      const authStore = useAuthStore();
      authStore.setSession('tok', { email: 'u@example.com', is_verified: false });
      vi.spyOn(authStore, 'fetchQuota').mockResolvedValue(null);
      const resendSpy = vi
        .spyOn(AuthService, 'resendVerification')
        .mockResolvedValueOnce({ message: 'sent' })
        .mockRejectedValueOnce(new Error('fail'));

      const wrapper = mount(AccountButton, {
        global: {
          plugins: [pinia, vuetify, i18n],
          stubs: {
            VMenu: { template: '<div><slot name="activator" :props="{}" /><slot /></div>' },
            AuthDialog: true,
          },
        },
      });

      await wrapper.get('[data-testid="resend-verification-btn"]').trigger('click');
      await flushPromises();
      expect(resendSpy).toHaveBeenCalledTimes(1);
      expect(wrapper.get('[data-testid="resend-verification-status"]').text()).toContain(
        'Verification email sent'
      );

      await wrapper.get('[data-testid="resend-verification-btn"]').trigger('click');
      await flushPromises();
      expect(wrapper.get('[data-testid="resend-verification-status"]').text()).toContain(
        'Could not send verification email'
      );
    });

    it('computes selection offsets when range endpoints are Element nodes', () => {
      const container = document.createElement('div');
      container.innerHTML = '<span>She has </span><mark>microcephaly</mark><span> today</span>';
      document.body.appendChild(container);

      const range = document.createRange();
      range.setStart(container, 1); // right before <mark>
      range.setEnd(container, 2); // right after <mark>

      expect(computeSelectionOffsets(container, range)).toEqual({ start: 8, end: 20 });
    });

    it('updates availableLanguages and sexOptions reactively on locale change', async () => {
      vi.spyOn(PhentrieveService, 'getConfigInfo').mockResolvedValue({
        available_embedding_models: [{ id: 'test-model' }],
        default_embedding_model: 'test-model',
      });
      const wrapper = mount(QueryInterface, {
        global: {
          plugins: [pinia, vuetify, i18n],
          stubs: { ResultsDisplay: true, 'v-navigation-drawer': true },
          provide: {
            [routeLocationKey]: { query: {} },
            [routerKey]: { replace: vi.fn().mockResolvedValue(undefined) },
          },
        },
      });
      expect(wrapper.vm.availableLanguages[0].text).toBe('Auto-detect');
      expect(wrapper.vm.sexOptions[1].title).toBe('Female');

      i18n.global.locale.value = 'de';
      await wrapper.vm.$nextTick();

      expect(wrapper.vm.availableLanguages[0].text).toBe(de.common.auto);
      expect(wrapper.vm.sexOptions[1].title).toBe(de.phenopacket.sexFemale);
    });

    it('gives ResultItem details toggle button an accessible aria-label', async () => {
      const wrapper = mount(ResultItem, {
        props: {
          rank: 1,
          result: { hpo_id: 'HP:0001250', label: 'Seizure', definition: 'A transient occurrence.' },
        },
        global: { plugins: [vuetify, i18n] },
      });

      const btn = wrapper.get('[data-testid="result-item-details-toggle"]');
      expect(btn.attributes('aria-label')).toBe('Show details');
      await btn.trigger('click');
      expect(btn.attributes('aria-label')).toBe('Hide details');
    });

    it('shows labels and dates as they are, without HTML entities', () => {
      const terms = "Cranial suture/fontanelle, doll's eye";
      const key = 'queryInterface.phenotypeCollection.leftOutOfPhenopacket';
      expect(i18nSingleton.global.t(key, { terms })).toContain(terms);
    });

    it('never passes parameters to messages rendered as HTML', () => {
      // Parameters are not escaped, so they would be an injection there
      Object.values(
        import.meta.glob('../**/*.vue', { query: '?raw', import: 'default', eager: true })
      )
        .flatMap((source) => source.match(/v-html="[^"]*"/g) ?? [])
        .forEach((binding) => expect(binding).toMatch(/^v-html="\$?t\((['`])[^,]*\1\)"$/));
    });

    it('lazily loads non-English locales via loadLocale', async () => {
      await loadLocale('de');
      expect(i18nSingleton.global.locale.value).toBe('de');
      expect(i18nSingleton.global.t('common.auto')).toBe(de.common.auto);
      await loadLocale('en');
    });
  });

  describe('Gate 1 polish: TutorialOverlay immediate render/callbacks and PII import retry', () => {
    it('renders immediately when mounted with visible=true without clobbering service callbacks', () => {
      const onComplete = vi.fn();
      const onSkip = vi.fn();
      tutorialService.initializeSteps([
        {
          element: null,
          titleKey: 'tutorial.step1.title',
          contentKey: 'tutorial.step1.content',
        },
      ]);
      tutorialService.onComplete(onComplete);
      tutorialService.onSkip(onSkip);
      tutorialService.start();

      const wrapper = mount(TutorialOverlay, {
        props: { visible: true },
        global: { plugins: [vuetify, i18n] },
      });

      expect(wrapper.vm.isVisible).toBe(true);
      expect(wrapper.vm.currentStep?.titleKey).toBe('tutorial.step1.title');
      expect(wrapper.find('.tutorial-overlay').exists()).toBe(true);

      wrapper.vm.skipTutorial();
      expect(onSkip).toHaveBeenCalledTimes(1);
      expect(wrapper.emitted('update:visible')).toEqual([[false]]);

      wrapper.vm.finishTutorial();
      expect(onComplete).toHaveBeenCalledTimes(1);

      wrapper.unmount();
    });

    it('recovers in usePiiReviewFlow after a transient dynamic import failure', async () => {
      let shouldFail = true;
      vi.resetModules();
      vi.doMock('../pii', async () => {
        if (shouldFail) {
          throw new Error('transient chunk error');
        }
        return vi.importActual('../pii');
      });

      try {
        const { usePiiReviewFlow } = await import('../composables/usePiiReviewFlow');
        const flow = usePiiReviewFlow();

        await expect(
          flow.scanSubmissionForPii({ text: 'MRN: AB-123456 with seizures', locale: 'en' })
        ).rejects.toThrow();

        shouldFail = false;
        vi.resetModules();

        const retryResult = await flow.scanSubmissionForPii({
          text: 'MRN: AB-123456 with seizures',
          locale: 'en',
        });
        expect(retryResult.needsReview).toBe(true);
      } finally {
        vi.doUnmock('../pii');
        vi.resetModules();
      }
    });
  });
});
