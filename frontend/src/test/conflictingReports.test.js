import { describe, it, expect, beforeEach, vi } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import { mount } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import en from '../locales/en.json';

const downloadJson = vi.fn();
const downloadText = vi.fn();
vi.mock('../composables/useFileDownload', () => ({
  useFileDownload: () => ({ downloadJson, downloadText, downloadBlob: vi.fn() }),
}));

import FullTextResponseReceipt from '../components/FullTextResponseReceipt.vue';
import FullTextNoteCurator from '../components/FullTextNoteCurator.vue';
import PhenotypeCollectionPanel from '../components/PhenotypeCollectionPanel.vue';
import ResultsDisplay from '../components/ResultsDisplay.vue';
import { usePhenotypeCollection } from '../composables/usePhenotypeCollection';
import { useConversationStore } from '../stores/conversation';
import { useFullTextCurationStore } from '../stores/fullTextCuration';

const vuetify = createVuetify({ components, directives });
const i18n = createI18n({ legacy: false, locale: 'en', messages: { en } });

const note = 'No seizures at present. History of febrile seizures in infancy.';
const negated = {
  hpo_id: 'HP:0001250',
  name: 'Seizure',
  status: 'negated',
  excluded: true,
  temporality: 'current',
  confidence: 0.7,
  modifiers: [{ term_id: 'HP:0012828', label: 'Severe' }],
  text_attributions: [{ chunk_id: 1, start_char: 3, end_char: 11 }],
};
const historical = {
  hpo_id: 'HP:0001250',
  name: 'Seizure',
  status: 'present',
  excluded: false,
  temporality: 'historical',
  confidence: 0.9,
  text_attributions: [{ chunk_id: 1, start_char: 43, end_char: 51 }],
};

function itemWith(terms, id = 'turn-1') {
  return {
    id,
    query: note,
    type: 'textProcess',
    response: {
      processed_chunks: [{ chunk_id: 1, text: note, start_char: 0, end_char: note.length }],
      aggregated_hpo_terms: terms,
    },
  };
}

describe('a term reported both as present and as negated', () => {
  let pinia;

  beforeEach(() => {
    pinia = createPinia();
    setActivePinia(pinia);
    vi.clearAllMocks();
  });

  const mountWith = (component, props) =>
    mount(component, {
      props,
      global: {
        plugins: [pinia, vuetify, i18n],
        stubs: {
          'v-navigation-drawer': { template: '<div><slot /><slot name="append" /></div>' },
        },
      },
    });

  function collectAll(terms, id) {
    const receipt = mountWith(FullTextResponseReceipt, {
      item: itemWith(terms, id),
      noteText: note,
      collectedPhenotypes: useConversationStore().collectedPhenotypes,
    });
    receipt.vm.emitAddAll();
    receipt.vm.emitAddAll();
    const collection = usePhenotypeCollection();
    receipt.emitted('add-all-to-collection')[0][0].forEach((p) => collection.addPhenotype(p));
    return { receipt, collection };
  }

  it.each([
    ['negation first', [negated, historical]],
    ['negation last', [historical, negated]],
  ])('is one observed finding with the negation noted, everywhere (%s)', async (_label, terms) => {
    const { receipt, collection } = collectAll(terms);

    const rows = receipt.findAll('[data-testid="full-text-response-phenotype"]');
    expect(rows).toHaveLength(1);
    expect(rows[0].find('.assertion-chip').exists()).toBe(false);
    expect(rows[0].get('[data-testid="historical-badge"]').text()).toBe('Historical');
    expect(rows[0].get('[data-testid="conflict-note"]').text()).toContain('Negated (Current)');
    expect(rows[0].text()).toContain('0.90');

    const store = useConversationStore();
    expect(store.collectedPhenotypes).toHaveLength(1);
    expect(store.collectedPhenotypes[0]).toMatchObject({
      assertion_status: 'affirmed',
      temporality: 'historical',
      also_reported: [{ status: 'negated', temporality: 'current' }],
    });
    // "Severe" qualified the excluded report, not the observed one.
    expect(store.collectedPhenotypes[0].modifiers).toBeUndefined();

    const panel = mountWith(PhenotypeCollectionPanel, {
      panelOpen: true,
      phenotypes: store.collectedPhenotypes,
    });
    expect(panel.get('[data-testid="conflict-note"]').text()).toContain('Negated (Current)');

    collection.exportAsPhenopacket();
    const [feature] = downloadJson.mock.calls[0][0].phenotypicFeatures;
    expect(feature.excluded).toBe(false);
    expect(feature.evidence[0].reference.description).toBe(
      'Temporality: historical | Also reported: negated (current)'
    );
    collection.exportCollectionAsText();
    expect(downloadText.mock.calls[0][0]).toContain('Also reported: negated (current)');
  });

  it('keeps an undisputed negation negated and unannotated', () => {
    const { receipt, collection } = collectAll([negated]);

    expect(receipt.find('[data-testid="conflict-note"]').exists()).toBe(false);
    expect(receipt.get('.assertion-chip').text()).toBe('Negated');
    collection.exportAsPhenopacket();
    const [feature] = downloadJson.mock.calls[0][0].phenotypicFeatures;
    expect(feature.excluded).toBe(true);
    expect(feature.modifiers).toEqual([{ id: 'HP:0012828', label: 'Severe' }]);
    expect(feature.evidence[0].reference.description).toBe('Temporality: current');
  });

  it('merges the reports of two turns instead of ignoring the second one', () => {
    collectAll([negated], 'turn-1');
    collectAll([historical], 'turn-2');

    const [entry] = useConversationStore().collectedPhenotypes;
    expect(entry).toMatchObject({
      assertion_status: 'affirmed',
      temporality: 'historical',
      also_reported: [{ status: 'negated', temporality: 'current' }],
    });
    expect(entry.modifiers).toBeUndefined();
  });

  it('collects the finding, not only the clicked mark, from the note', async () => {
    const wrapper = mountWith(FullTextNoteCurator, {
      item: itemWith([negated, historical]),
      noteText: note,
      expanded: true,
    });
    const [negatedMark] = useFullTextCurationStore().annotationsForTurn('turn-1');
    wrapper.vm.onSpanActivate({ annotationIds: [negatedMark.id], rect: null, text: 'seizures' });
    wrapper.vm.onAddToCollection();

    expect(wrapper.emitted('add-to-collection')[0][0]).toMatchObject({
      assertion_status: 'affirmed',
      also_reported: [{ status: 'negated', temporality: 'current' }],
    });
  });

  it('respects the status the user set by hand when the term is added again', () => {
    collectAll([historical], 'turn-1');
    const store = useConversationStore();
    store.toggleAssertionStatus(0);
    expect(store.collectedPhenotypes[0].assertion_status).toBe('negated');
    expect(store.collectedPhenotypes[0].also_reported).toBeUndefined();

    collectAll([historical], 'turn-2');
    expect(store.collectedPhenotypes[0].assertion_status).toBe('negated');
  });

  it('swaps the two reports when the user picks the other side of the conflict', () => {
    collectAll([negated, historical]);
    const store = useConversationStore();
    store.toggleAssertionStatus(0);
    expect(store.collectedPhenotypes[0]).toMatchObject({
      assertion_status: 'negated',
      temporality: 'current',
      also_reported: [{ status: 'affirmed', temporality: 'historical' }],
    });
    store.toggleAssertionStatus(0);
    expect(store.collectedPhenotypes[0]).toMatchObject({
      assertion_status: 'affirmed',
      also_reported: [{ status: 'negated', temporality: 'current' }],
    });
  });

  it('offers a query hit again when the collected term says the opposite', () => {
    const responseData = {
      query_assertion_status: 'negated',
      results: [{ hpo_id: 'HP:0001250', label: 'Seizure', similarity: 0.9 }],
    };
    const addButton = (collected) =>
      mountWith(ResultsDisplay, { responseData, collectedPhenotypes: collected }).get('.add-btn');

    const entry = { hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'affirmed' };
    expect(addButton([entry]).attributes('disabled')).toBeUndefined();
    expect(
      addButton([{ ...entry, assertion_status: 'negated' }]).attributes('disabled')
    ).toBeDefined();
  });

  describe('and corrected by hand', () => {
    const correct = (status) => {
      const curation = useFullTextCurationStore();
      const [mark] = curation.annotationsForTurn('turn-1');
      curation.replaceTerm('turn-1', mark.id, { hpoId: mark.hpoId, label: mark.label, status });
    };
    const mountNote = (terms) =>
      mountWith(FullTextNoteCurator, { item: itemWith(terms), noteText: note, expanded: true });

    it('stays negated however often and from wherever it is added', () => {
      const terms = [historical, { ...historical, text_attributions: [] }];
      const wrapper = mountNote(terms);
      correct('negated');
      const store = useConversationStore();
      const expected = {
        assertion_status: 'negated',
        assertion_set_by_user: true,
        also_reported: [{ status: 'affirmed', temporality: 'historical' }],
      };

      collectAll(terms);
      expect(store.collectedPhenotypes[0]).toMatchObject(expected);
      const { collection } = collectAll(terms);
      expect(store.collectedPhenotypes[0]).toMatchObject(expected);

      const [mark] = useFullTextCurationStore().annotationsForTurn('turn-1');
      wrapper.vm.onSpanActivate({ annotationIds: [mark.id], rect: null, text: 'seizures' });
      wrapper.vm.onAddToCollection();
      collection.addPhenotype(wrapper.emitted('add-to-collection')[0][0]);
      expect(store.collectedPhenotypes).toHaveLength(1);
      expect(store.collectedPhenotypes[0]).toMatchObject(expected);

      collection.exportAsPhenopacket();
      expect(downloadJson.mock.calls[0][0].phenotypicFeatures[0].excluded).toBe(true);
    });

    it('overrides what was collected before the correction', () => {
      mountNote([historical]);
      collectAll([historical]);
      correct('negated');
      collectAll([historical]);
      expect(useConversationStore().collectedPhenotypes[0]).toMatchObject({
        assertion_status: 'negated',
      });
    });
  });
});
