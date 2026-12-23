import { describe, it, expect, vi, afterEach } from 'vitest';
import { mount } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import en from '../../locales/en.json';

const vuetify = createVuetify({ components, directives });
const i18n = createI18n({
  legacy: false,
  locale: 'en',
  messages: { en },
  missing: () => '',
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('ResultsDisplay', () => {
  it('does not log while validating responseData props', async () => {
    const debugSpy = vi.spyOn(console, 'debug').mockImplementation(() => {});
    const logModule = await import('../../services/logService');
    const serviceDebugSpy = vi.spyOn(logModule.logService, 'debug').mockImplementation(() => {});
    const component = (await import('../../components/ResultsDisplay.vue')).default;

    mount(component, {
      props: {
        resultType: 'query',
        responseData: {
          model_used_for_retrieval: 'test-model',
          language_detected: 'en',
          query_assertion_status: 'affirmed',
          results: [],
        },
      },
      global: {
        plugins: [vuetify, i18n],
        stubs: {
          ResultItem: true,
        },
      },
    });

    expect(debugSpy).not.toHaveBeenCalled();
    expect(serviceDebugSpy).not.toHaveBeenCalled();
  });

  // Log entries are reactive state: writing one while rendering re-renders without end.
  it.each([undefined, 'org/test-model'])('does not log while rendering model %s', async (model) => {
    const { logService } = await import('../../services/logService');
    const spies = ['debug', 'info', 'warn'].map((level) => vi.spyOn(logService, level));
    const component = (await import('../../components/ResultsDisplay.vue')).default;

    const wrapper = mount(component, {
      props: {
        responseData: {
          model_used_for_retrieval: model,
          results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
        },
      },
      global: { plugins: [vuetify, i18n], stubs: { ResultItem: true } },
    });

    spies.forEach((spy) => expect(spy).not.toHaveBeenCalled());
    expect(wrapper.get('.model-name').text()).toBe(model ? 'Model: test-model' : 'Model:');
  });

  it('shows the default error for text processing results without a valid turn id', async () => {
    const component = (await import('../../components/ResultsDisplay.vue')).default;
    const wrapper = mount(component, {
      props: {
        resultType: 'textProcess',
        responseData: {
          meta: { extraction_backend: 'standard' },
          processed_chunks: [],
          aggregated_hpo_terms: [{ hpo_id: 'HP:0001250', name: 'Seizure' }],
        },
      },
      global: {
        plugins: [vuetify, i18n],
        stubs: {
          ResultItem: true,
        },
      },
    });

    expect(wrapper.text()).toContain(i18n.global.t('resultsDisplay.defaultError'));
  });

  it('logs only hpo_id, assertion_status, and modifierCount when adding a phenotype', async () => {
    const logModule = await import('../../services/logService');
    const infoSpy = vi.spyOn(logModule.logService, 'info').mockImplementation(() => {});
    const component = (await import('../../components/ResultsDisplay.vue')).default;

    const wrapper = mount(component, {
      props: {
        resultType: 'query',
        responseData: {
          query_assertion_status: 'affirmed',
          results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
        },
      },
      global: { plugins: [vuetify, i18n], stubs: { ResultItem: true } },
    });

    wrapper.vm.addToCollection(
      {
        hpo_id: 'HP:0001250',
        label: 'Seizure',
        modifiers: [
          {
            term_id: 'HP:0012828',
            label: 'Severe',
            segments: [{ start: 0, end: 18, text: 'severe Jane Secret' }],
          },
        ],
      },
      'affirmed'
    );

    expect(infoSpy).toHaveBeenCalledWith('Adding phenotype to collection from results', {
      hpo_id: 'HP:0001250',
      assertion_status: 'affirmed',
      modifierCount: 1,
    });
    expect(JSON.stringify(infoSpy.mock.calls)).not.toContain('Jane Secret');
  });
});

describe('AdvancedOptionsPanel', () => {
  it('uses a localized human-readable label for the visible LLM mode option', async () => {
    const component = (await import('../../components/AdvancedOptionsPanel.vue')).default;
    const wrapper = mount(component, {
      props: {
        visible: true,
        isTextProcessModeActive: true,
        textProcessOptions: {
          extractionBackend: 'llm',
          llmModel: 'gemini-3.1-flash-lite',
          llmMode: 'two_phase',
        },
      },
      global: {
        plugins: [vuetify, i18n],
      },
    });

    const llmModeSelect = wrapper
      .findAllComponents({ name: 'VSelect' })
      .find((select) => select.props('modelValue') === 'two_phase');

    expect(llmModeSelect).toBeDefined();
    expect(llmModeSelect.props('items')).toContainEqual({
      title: i18n.global.t('queryInterface.advancedOptions.llmModes.twoPhase'),
      value: 'two_phase',
    });
  });

  it('uses the shared LLM defaults supplied by the parent when textProcessOptions omits them', async () => {
    const component = (await import('../../components/AdvancedOptionsPanel.vue')).default;
    const wrapper = mount(component, {
      props: {
        visible: true,
        isTextProcessModeActive: true,
        defaultLlmModel: 'gemini-3.1-flash-lite',
        defaultLlmMode: 'two_phase',
        textProcessOptions: {
          extractionBackend: 'llm',
        },
      },
      global: {
        plugins: [vuetify, i18n],
      },
    });

    const textFields = wrapper.findAllComponents({ name: 'VTextField' });
    const llmModeSelect = wrapper
      .findAllComponents({ name: 'VSelect' })
      .find((select) => select.props('modelValue') === 'two_phase');

    expect(textFields.some((field) => field.props('modelValue') === 'gemini-3.1-flash-lite')).toBe(
      true
    );
    expect(llmModeSelect).toBeDefined();
  });

  describe('for a query about somebody', () => {
    async function mountFor(experiencer) {
      const component = (await import('../../components/ResultsDisplay.vue')).default;
      return mount(component, {
        props: {
          responseData: {
            query_assertion_status: 'affirmed',
            ...(experiencer === undefined ? {} : { query_experiencer: experiencer }),
            results: [{ hpo_id: 'HP:0002650', label: 'Scoliosis', similarity: 0.9 }],
          },
        },
        global: { plugins: [vuetify, i18n] },
      });
    }

    it.each([
      ['family_history', 'Family history', 'not about the patient'],
      ['other', 'Other people', 'not about the patient'],
      ['unknown', 'Person unclear', 'not clear'],
      ['a_new_value', 'Person unclear', 'not clear'],
    ])('other than the patient (%s), says so and offers no adding', async (value, title, hint) => {
      const wrapper = await mountFor(value);
      const notice = wrapper.get('[data-testid="query-other-person"]').text();
      expect(notice).toContain(title);
      expect(notice).toContain(hint);
      expect(wrapper.text()).toContain('Scoliosis');
      expect(wrapper.find('.add-btn').exists()).toBe(false);
    });

    it.each([['proband'], [null], [undefined]])(
      'who is the patient or not told (%s), adds results as before',
      async (value) => {
        const wrapper = await mountFor(value);
        expect(wrapper.find('[data-testid="query-other-person"]').exists()).toBe(false);
        await wrapper.get('.add-btn').trigger('click');
        expect(wrapper.emitted('add-to-collection')[0][0]).toMatchObject({
          hpo_id: 'HP:0002650',
          assertion_status: 'affirmed',
        });
      }
    );
  });
});
