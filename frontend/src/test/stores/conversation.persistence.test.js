import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import { createApp } from 'vue';
import piniaPluginPersistedstate from 'pinia-plugin-persistedstate';
import { useConversationStore } from '../../stores/conversation';
import { useFullTextCurationStore } from '../../stores/fullTextCuration';

const STORAGE_KEY = 'phentrieve-conversation';

function installPersistedPinia() {
  const pinia = createPinia();
  pinia.use(piniaPluginPersistedstate);
  createApp({}).use(pinia);
  setActivePinia(pinia);
}

describe('Conversation Store persistence privacy', () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    localStorage.clear();
  });

  afterEach(() => {
    localStorage.clear();
  });

  it('stores redacted durable query history when a redacted query is provided', () => {
    const store = useConversationStore();

    store.addQuery({
      query: 'Patient Jane Doe has seizures',
      redactedQuery: 'Patient [REDACTED_NAME] has seizures',
      terms: [],
    });

    expect(store.queryHistory[0]).toMatchObject({
      query: '[redacted]',
      redactedQuery: 'Patient [REDACTED_NAME] has seizures',
      rawQuerySessionOnly: 'Patient Jane Doe has seizures',
    });
  });

  it('uses a safe fallback when no redacted query is provided', () => {
    const store = useConversationStore();

    store.addQuery({
      query: 'Patient Jane Doe has seizures',
      terms: [],
    });

    expect(store.queryHistory[0]).toMatchObject({
      query: '[redacted]',
      redactedQuery: '[redacted]',
      rawQuerySessionOnly: 'Patient Jane Doe has seizures',
    });
  });

  it('does not persist session-only raw query text, redactedQuery prose, or negated_qualifier', () => {
    installPersistedPinia();
    const store = useConversationStore();
    const curation = useFullTextCurationStore();

    const turnId = store.addQuery({
      query: 'Patient Jane Doe has seizures',
      redactedQuery: 'Patient [REDACTED_NAME] has seizures',
      terms: [],
      response: {
        aggregated_hpo_terms: [
          {
            hpo_id: 'HP:0001250',
            name: 'Seizure',
            negated_qualifier: 'no family history in Jane Doe',
            modifiers: [
              {
                term_id: 'HP:0012828',
                label: 'Severe',
                negated_qualifier: 'not severe per Dr. Smith',
              },
            ],
          },
        ],
      },
    });
    store.addPhenotype({
      hpo_id: 'HP:0001250',
      label: 'Seizure',
      negated_qualifier: 'no seizures reported by Jane Doe',
    });
    curation.seedTurn(turnId, [
      {
        id: 'a1',
        hpoId: 'HP:0001250',
        label: 'Seizure',
        negated_qualifier: 'denied by Jane Doe',
        modifiers: [
          {
            term_id: 'HP:0012828',
            label: 'Severe',
            negated_qualifier: 'modifier negated by Jane Doe',
          },
        ],
      },
    ]);
    store.$persist();
    curation.$persist();

    // Live in-memory redactedQuery remains intact for the active session
    expect(store.queryHistory[0].redactedQuery).toBe('Patient [REDACTED_NAME] has seizures');

    const persisted = localStorage.getItem(STORAGE_KEY);
    const parsed = JSON.parse(persisted);

    expect(parsed.queryHistory[0].redactedQuery).toBe('[redacted]');
    expect(persisted).not.toContain('Patient [REDACTED_NAME] has seizures');
    expect(persisted).not.toContain('Patient Jane Doe has seizures');
    expect(persisted).not.toContain('negated_qualifier');
    expect(persisted).not.toContain('Jane Doe');
    expect(persisted).not.toContain('Dr. Smith');
    expect(parsed.queryHistory[0]).not.toHaveProperty('rawQuerySessionOnly');

    const persistedCuration = localStorage.getItem('phentrieve-fulltext-curation');
    expect(persistedCuration).not.toContain('negated_qualifier');
    expect(persistedCuration).not.toContain('Jane Doe');
  });

  it('replaces pre-upgrade persisted redactedQuery prose with the placeholder on hydrate', () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        queryHistory: [
          {
            id: 'legacy-1',
            query: 'Patient Jane Doe has seizures',
            redactedQuery: 'Patient [REDACTED_NAME] has seizures',
            loading: false,
            response: null,
          },
        ],
        collectedPhenotypes: [],
      })
    );

    installPersistedPinia();
    const store = useConversationStore();

    expect(store.queryHistory[0].query).toBe('[redacted]');
    expect(store.queryHistory[0].redactedQuery).toBe('[redacted]');
  });
});
