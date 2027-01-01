import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mergeById } from '../../stores/syncedStorage';

const HISTORY = 'phentrieve-conversation';
const PHENOTYPES = 'phentrieve-phenotypes';
const CURATION = 'phentrieve-fulltext-curation';

const stored = (key) => JSON.parse(localStorage.getItem(key));

/** Load the stores like a new page would: fresh modules, state from localStorage. */
async function openTab() {
  vi.resetModules();
  const { createPinia, setActivePinia } = await import('pinia');
  const { default: persistedstate } = await import('pinia-plugin-persistedstate');
  const { createApp, nextTick } = await import('vue');
  const pinia = createPinia();
  pinia.use(persistedstate);
  createApp({}).use(pinia);
  setActivePinia(pinia);
  const { useConversationStore } = await import('../../stores/conversation');
  const { useFullTextCurationStore } = await import('../../stores/fullTextCuration');
  const { storageFailed, storageWarningVisible, dismissStorageWarning, flushSyncedStorage } =
    await import('../../stores/syncedStorage');
  return {
    store: useConversationStore(),
    curation: useFullTextCurationStore(),
    storageFailed,
    storageWarningVisible,
    dismissStorageWarning,
    flushSyncedStorage,
    settle: nextTick,
  };
}

/** Let a tab write, then tell the other ones (the browser does so for other tabs only). */
async function sync(tab) {
  await tab.settle();
  tab.flushSyncedStorage();
  for (const key of [HISTORY, PHENOTYPES, CURATION]) {
    window.dispatchEvent(new StorageEvent('storage', { key, newValue: localStorage.getItem(key) }));
  }
}

const seizure = { hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'negated' };
const ataxia = { hpo_id: 'HP:0001251', label: 'Ataxia', assertion_status: 'affirmed' };
const ids = (store) => store.collectedPhenotypes.map(({ hpo_id }) => hpo_id);

function legacyState(extra = {}) {
  return {
    queryHistory: [
      {
        id: 'old-1',
        query: '[redacted]',
        type: 'textProcess',
        loading: false,
        response: {
          processed_chunks: [
            { chunk_id: 1, text: '' },
            { chunk_id: 2, text: '' },
          ],
          aggregated_hpo_terms: [{ hpo_id: 'HP:0001250', name: 'Seizure' }],
        },
      },
    ],
    collectedPhenotypes: [{ ...seizure, added_at: '2025-01-01T00:00:00Z' }],
    maxHistoryLength: 80,
    showCollectionPanel: true,
    ...extra,
  };
}

/** In-memory localStorage that can run full: `accepts(key, value)` decides about a write. */
function createStorage() {
  const items = new Map();
  return {
    accepts: () => true,
    getItem: (key) => items.get(key) ?? null,
    setItem: vi.fn(function (key, value) {
      if (!this.accepts(key, value)) throw new DOMException('full', 'QuotaExceededError');
      items.set(key, value);
    }),
    /** Allow `limit` characters over all entries. */
    limit(limit) {
      this.accepts = (key, value) =>
        [...items].reduce((sum, [k, v]) => (k === key ? sum : sum + v.length), value.length) <=
        limit;
    },
  };
}

let closeTabs;

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal('localStorage', createStorage());
  const listeners = [];
  const addEventListener = window.addEventListener.bind(window);
  vi.spyOn(window, 'addEventListener').mockImplementation((...args) => {
    listeners.push(args);
    addEventListener(...args);
  });
  closeTabs = () => listeners.forEach((args) => window.removeEventListener(...args));
});
afterEach(() => {
  closeTabs();
  vi.restoreAllMocks();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('data saved by an earlier version', () => {
  it('keeps the phenotypes and moves them to their own entry', async () => {
    localStorage.setItem(HISTORY, JSON.stringify(legacyState()));
    const { store } = await openTab();

    expect(store.collectedPhenotypes).toHaveLength(1);
    expect(store.collectedPhenotypes[0]).toMatchObject(seizure);
    expect(store.maxHistoryLength).toBe(80);
    expect(store.queryHistory).toHaveLength(1);
    expect(stored(PHENOTYPES).collectedPhenotypes[0]).toMatchObject(seizure);
    expect(stored(HISTORY)).not.toHaveProperty('collectedPhenotypes');

    const next = await openTab();
    expect(ids(next.store)).toEqual([seizure.hpo_id]);
    expect(next.store.queryHistory[0].response.aggregated_hpo_terms).toHaveLength(1);
    expect(next.store.queryHistory[0].response.processed_chunk_count).toBe(2);
  });

  it('moves them even if the storage is full', async () => {
    const state = legacyState();
    state.queryHistory[0].response.processed_chunks = Array.from({ length: 500 }, (_, i) => ({
      chunk_id: i,
      text: '',
    }));
    const raw = JSON.stringify(state);
    localStorage.setItem(HISTORY, raw);
    localStorage.limit(raw.length);
    const { storageFailed } = await openTab();

    expect(storageFailed.value).toBe(false);
    expect(stored(PHENOTYPES).collectedPhenotypes).toHaveLength(1);
  });

  it('leaves them where they are while they cannot be moved', async () => {
    localStorage.setItem(HISTORY, JSON.stringify(legacyState()));
    localStorage.accepts = (key) => key !== PHENOTYPES;
    const { storageFailed } = await openTab();

    expect(storageFailed.value).toBe(true);
    expect(stored(HISTORY).collectedPhenotypes[0]).toMatchObject(seizure);
    localStorage.accepts = () => true;
    expect(ids((await openTab()).store)).toEqual([seizure.hpo_id]);
  });

  it('does not bring back phenotypes the user has deleted since', async () => {
    localStorage.setItem(HISTORY, JSON.stringify(legacyState()));
    const { store, settle } = await openTab();
    store.clearPhenotypes();
    await settle();

    expect(ids((await openTab()).store)).toEqual([]);
  });

  it('starts empty instead of failing on unreadable content', async () => {
    localStorage.setItem(HISTORY, '{"queryHistory":[');
    const { store } = await openTab();
    expect(store.queryHistory).toEqual([]);
  });
});

describe('damaged content', () => {
  it('is skipped item by item, also when another tab stores it', async () => {
    const damaged = {
      [HISTORY]: { queryHistory: [null, { id: 'a', query: 'x' }, 5] },
      [PHENOTYPES]: { collectedPhenotypes: [null, ataxia] },
      [CURATION]: { turns: { a: { seeded: true, seed: null, annotations: 5 } } },
    };
    const store = (content) =>
      Object.entries(content).forEach(([key, value]) =>
        localStorage.setItem(key, JSON.stringify(value))
      );
    store(damaged);
    const tab = await openTab();
    expect(tab.store.queryHistory.map(({ id }) => id)).toEqual(['a']);
    expect(ids(tab.store)).toEqual(['HP:0001251']);
    expect(tab.curation.annotationsForTurn('a')).toEqual([]);

    store({
      [HISTORY]: { queryHistory: {} },
      [PHENOTYPES]: { collectedPhenotypes: [null, ataxia, seizure] },
      [CURATION]: { turns: null },
    });
    await sync(tab);
    expect(ids(tab.store)).toEqual(['HP:0001251', 'HP:0001250']);
  });
});

describe('a tab that still runs an earlier version', () => {
  // It never reads the storage again, and saves everything it holds on each change
  const saveEarlier = (collectedPhenotypes) => {
    const newValue = JSON.stringify({ ...legacyState(), collectedPhenotypes });
    localStorage.setItem(HISTORY, newValue);
    window.dispatchEvent(new StorageEvent('storage', { key: HISTORY, newValue }));
  };
  const scoliosis = { hpo_id: 'HP:0002650', label: 'Scoliosis', assertion_status: 'affirmed' };

  describe.each([
    ['while the new one is open', false],
    ['before the new one is opened again', true],
  ])('%s', (_label, reopen) => {
    /** The new version after the earlier one has saved `phenotypes`. */
    async function after(tab, phenotypes) {
      await tab.settle();
      if (reopen) closeTabs();
      saveEarlier(phenotypes);
      const next = reopen ? await openTab() : tab;
      await next.settle();
      vi.advanceTimersByTime(600);
      return next;
    }

    it('adds, changes and removes phenotypes without losing those of the new one', async () => {
      saveEarlier([seizure, ataxia]);
      let tab = await openTab();
      tab.store.addPhenotype({ hpo_id: 'HP:0001324', label: 'Weakness' });

      tab = await after(tab, [seizure, ataxia, scoliosis]);
      expect(ids(tab.store).sort()).toEqual([
        'HP:0001250',
        'HP:0001251',
        'HP:0001324',
        'HP:0002650',
      ]);

      tab = await after(tab, [{ ...seizure, assertion_status: 'affirmed' }, scoliosis]);
      expect(ids(tab.store).sort()).toEqual(['HP:0001250', 'HP:0001324', 'HP:0002650']);
      const changed = tab.store.collectedPhenotypes.find((p) => p.hpo_id === seizure.hpo_id);
      expect(changed.assertion_status).toBe('affirmed');
      expect(ids((await openTab()).store)).toHaveLength(3);
    });

    it('does not bring back what was deleted in the new one', async () => {
      saveEarlier([seizure, ataxia]);
      let tab = await openTab();
      tab.store.removePhenotype(0);
      tab = await after(tab, [seizure, ataxia, scoliosis]);
      expect(ids(tab.store).sort()).toEqual([ataxia.hpo_id, scoliosis.hpo_id].sort());
    });

    it('clears the collection for good', async () => {
      saveEarlier([seizure]);
      const tab = await after(await openTab(), []);
      expect(ids(tab.store)).toEqual([]);
      expect(ids((await openTab()).store)).toEqual([]);
    });

    it('does not clear it by never having had any phenotypes', async () => {
      const tab = await openTab();
      tab.store.addPhenotype(ataxia);
      const next = await after(tab, []);
      expect(ids(next.store)).toEqual([ataxia.hpo_id]);
    });
  });

  it('finds no phenotypes with the history that the new one has cleared', async () => {
    saveEarlier([seizure]);
    const { store, settle } = await openTab();
    store.addPhenotype(ataxia);
    store.addQuery({ query: 'x', loading: false });
    await settle();
    vi.advanceTimersByTime(600);
    expect(stored(HISTORY)).not.toHaveProperty('collectedPhenotypes');

    store.clearPhenotypes();
    await settle();
    vi.advanceTimersByTime(600);
    expect(localStorage.getItem(HISTORY) + localStorage.getItem(PHENOTYPES)).not.toContain(
      'Ataxia'
    );
    expect(stored(PHENOTYPES)).toEqual({ collectedPhenotypes: [] });
  });
});

describe('a full storage', () => {
  it('warns again after a dismissal as soon as another write fails, but not before', async () => {
    const { store, storageWarningVisible, dismissStorageWarning, settle } = await openTab();
    localStorage.accepts = () => false;
    store.addPhenotype(ataxia);
    await settle();
    expect(storageWarningVisible.value).toBe(true);
    dismissStorageWarning();
    vi.advanceTimersByTime(600);
    dismissStorageWarning();
    vi.advanceTimersByTime(60000);
    expect(storageWarningVisible.value).toBe(false);

    store.addPhenotype(seizure);
    await settle();
    expect(storageWarningVisible.value).toBe(true);
    localStorage.accepts = () => true;
    store.$persist();
    expect(storageWarningVisible.value).toBe(false);
  });

  it('still saves a collected phenotype when the history does not fit', async () => {
    const { store, storageFailed, settle } = await openTab();
    localStorage.limit(2000);
    store.addQuery({ query: 'x', response: { filler: 'x'.repeat(5000) }, loading: false });
    store.addPhenotype(ataxia);
    await settle();
    store.$persist();

    expect(storageFailed.value).toBe(true);
    expect(ids((await openTab()).store)).toEqual([ataxia.hpo_id]);
  });

  it('reports a failed write and retries it once there is room', async () => {
    const { store, storageFailed, settle } = await openTab();
    store.addQuery({ query: 'x', response: { filler: 'x'.repeat(5000) }, loading: false });
    store.$persist();
    expect(storageFailed.value).toBe(false);

    localStorage.limit(localStorage.getItem(HISTORY).length + 10);
    store.addPhenotype(ataxia);
    await settle();
    expect(storageFailed.value).toBe(true);
    expect(stored(PHENOTYPES).collectedPhenotypes).toEqual([]);

    store.clearConversation();
    store.$persist();
    expect(storageFailed.value).toBe(false);
    expect(stored(PHENOTYPES).collectedPhenotypes).toHaveLength(1);
  });
});

describe('writing', () => {
  it('batches history changes and writes the rest when the page is left', async () => {
    const { store, settle } = await openTab();
    const writes = () => localStorage.setItem.mock.calls.filter(([key]) => key === HISTORY).length;
    for (let i = 0; i < 5; i += 1) {
      store.addQuery({ query: `q${i}` });
      await settle();
    }
    expect(writes()).toBe(0);
    vi.advanceTimersByTime(600);
    expect(writes()).toBe(1);
    expect(stored(HISTORY).queryHistory).toHaveLength(5);

    store.addQuery({ query: 'last' });
    await settle();
    window.dispatchEvent(new Event('pagehide'));
    expect(stored(HISTORY).queryHistory).toHaveLength(6);
  });
});

describe('two tabs', () => {
  it('keeps what both collected and queried', async () => {
    const a = await openTab();
    const b = await openTab();
    a.store.addPhenotype(seizure);
    a.store.addQuery({ query: 'a', loading: false });
    b.store.addPhenotype(ataxia);
    b.store.addQuery({ query: 'b', loading: false });
    await sync(a);
    await sync(b);

    const all = [seizure.hpo_id, ataxia.hpo_id].sort();
    expect(ids(a.store).sort()).toEqual(all);
    expect(ids(b.store).sort()).toEqual(all);
    expect(a.store.queryHistory).toHaveLength(2);
    expect(b.store.queryHistory).toHaveLength(2);
    const reloaded = await openTab();
    expect(ids(reloaded.store).sort()).toEqual(all);
    expect(reloaded.store.queryHistory).toHaveLength(2);
  });

  it('does not lose a phenotype when the other tab only toggles its panel', async () => {
    const a = await openTab();
    const b = await openTab();
    a.store.addPhenotype(seizure);
    await a.settle();
    // No storage event yet: B learns of it only when it writes itself
    b.store.toggleCollectionPanel();
    b.store.$persist();

    expect(ids((await openTab()).store)).toEqual([seizure.hpo_id]);
    expect(a.store.showCollectionPanel).toBe(true);
  });

  it('does not bring back what one of them deleted', async () => {
    const seedTab = await openTab();
    seedTab.store.addPhenotype(seizure);
    seedTab.store.addPhenotype(ataxia);
    const turn = seedTab.store.addQuery({ query: 'a', loading: false });
    await sync(seedTab);

    const a = await openTab();
    const b = await openTab();
    a.store.removePhenotype(0);
    a.store.clearConversation();
    // B changes something unrelated before it hears from A
    b.store.addPhenotype({ hpo_id: 'HP:0001252', label: 'Hypotonia' });
    await sync(a);
    await sync(b);

    for (const { store } of [a, b, await openTab()]) {
      expect(ids(store)).toEqual([ataxia.hpo_id, 'HP:0001252']);
      expect(store.queryHistory.some(({ id }) => id === turn)).toBe(false);
    }
  });

  it('keeps both reports when they collected one term with opposite assertions', async () => {
    const a = await openTab();
    const b = await openTab();
    a.store.addPhenotype(seizure);
    b.store.addPhenotype({ ...seizure, assertion_status: 'affirmed' });
    await sync(a);
    await sync(b);

    for (const { store } of [a, b]) {
      expect(store.collectedPhenotypes).toHaveLength(1);
      expect(store.collectedPhenotypes[0]).toMatchObject({
        assertion_status: 'affirmed',
        also_reported: [{ status: 'negated' }],
      });
    }
  });

  it('does not show a request of one tab as running in the other, but its result', async () => {
    const a = await openTab();
    const b = await openTab();
    const id = a.store.addQuery({ query: 'raw note' });
    await sync(a);
    expect(b.store.queryHistory).toHaveLength(0);
    b.store.addQuery({ query: 'b', loading: false });
    await sync(b);
    expect(a.store.findQueryById(id).loading).toBe(true);

    a.store.updateQueryResponse(id, { results: [{ hpo_id: 'HP:0001250' }] });
    await sync(a);
    expect(b.store.findQueryById(id).response.results).toHaveLength(1);
    expect(a.store.findQueryById(id).rawQuerySessionOnly).toBe('raw note');
  });

  it('comes to rest: a received change is not written back', async () => {
    const a = await openTab();
    const b = await openTab();
    b.store.toggleCollectionPanel();
    await sync(b);
    a.store.addPhenotype(seizure);
    a.store.addQuery({ query: 'a', loading: false });
    await sync(a);

    const { setItem } = localStorage;
    setItem.mockClear();
    await sync(b);
    await sync(a);
    expect(setItem).not.toHaveBeenCalled();
  });

  it('merges curation per turn and keeps the marks of the tab that has the note', async () => {
    const a = await openTab();
    const b = await openTab();
    const annotation = {
      id: 'auto-1',
      hpoId: 'HP:0001250',
      label: 'Seizure',
      status: 'affirmed',
      origin: 'auto',
      spans: [{ start: 0, end: 8, text: 'Seizures' }],
    };
    a.curation.seedTurn('t1', [annotation]);
    await sync(a);
    expect(b.curation.annotationsForTurn('t1')).toHaveLength(1);
    expect(localStorage.getItem(CURATION)).not.toContain('Seizures');

    b.curation.replaceTerm('t1', 'auto-1', { ...annotation, status: 'negated' });
    b.curation.seedTurn('t2', [annotation]);
    await sync(b);
    const [mark] = a.curation.annotationsForTurn('t1');
    expect(mark.status).toBe('negated');
    expect(mark.spans[0].text).toBe('Seizures');
    expect(a.curation.isSeeded('t2')).toBe(true);

    a.curation.dropTurn('t2');
    await sync(a);
    expect(b.curation.isSeeded('t2')).toBe(false);
  });
});

describe('mergeById', () => {
  const merge = (base, local, remote) =>
    mergeById({ base, local, live: local, remote, idOf: ({ id }) => id }).map(
      ({ id, v }) => `${id}${v ?? ''}`
    );
  const item = (id, v) => ({ id, v });

  it('takes the change of whichever side changed an item', () => {
    expect(merge([item('a', 1)], [item('a', 1)], [item('a', 2)])).toEqual(['a2']);
    expect(merge([item('a', 1)], [item('a', 2)], [item('a', 1)])).toEqual(['a2']);
  });

  it('lets a deletion win over a change on the other side', () => {
    expect(merge([item('a', 1)], [], [item('a', 2)])).toEqual([]);
    expect(merge([item('a', 1)], [item('a', 2)], [])).toEqual([]);
  });

  it('keeps everything when there is no common starting point', () => {
    expect(merge(undefined, [item('a')], [item('b')])).toEqual(['b', 'a']);
  });
});
