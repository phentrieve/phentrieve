/**
 * localStorage for pinia-plugin-persistedstate that several tabs can share.
 *
 * The plugin serializes the whole state on every mutation, ignores failed writes, and
 * overwrites whatever another tab stored in the meantime. This adapter batches writes,
 * reports failed ones in `storageFailed`, and merges the changes of other tabs.
 *
 * @module stores/syncedStorage
 */

import { computed, reactive, ref } from 'vue';

const adapters = [];
const failedKeys = reactive(new Set());

/** True while some state could not be written, i.e. would be lost on reload. */
export const storageFailed = computed(() => failedKeys.size > 0);

const failedWrites = ref(0);
const dismissedAt = ref(0);

/** Whether to warn: a dismissed warning comes back as soon as another write fails. */
export const storageWarningVisible = computed(
  () => storageFailed.value && failedWrites.value > dismissedAt.value
);

export function dismissStorageWarning() {
  dismissedAt.value = failedWrites.value;
}

function parse(raw) {
  try {
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function read(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** The objects of a stored list; anything else is damaged data that would break rendering. */
export const storedItems = (list) =>
  Array.isArray(list) ? list.filter((item) => item && typeof item === 'object') : [];

/** The parsed content of an entry, or null. */
export const readStored = (key) => parse(read(key));

/**
 * @param {Object} options
 * @param {string} options.key localStorage key
 * @param {number} [options.delay] Collect changes for this long (ms); 0 writes at once
 * @param {Function} options.serialize (state) => string, called only when writing
 * @param {Function} options.merge (store, { base, local, remote }) applies what another
 *   tab stored. All three are parsed snapshots: `base` is the last one this tab read or
 *   wrote, `local` its present state. It returns true to have the result written back.
 * @returns {{ attach: Function, flush: Function, save: Function, isSaved: Function,
 *   options: Object }} `options` belongs in the `persist` config of the store; call
 *   `attach(store)` from `beforeHydrate`
 */
export function createSyncedStorage({ key, delay = 0, serialize, merge }) {
  let store = null;
  let timer = null;
  let pending = false;
  let syncedRaw = null; // content of the storage when this tab last read or wrote it
  let syncedText = null; // this tab's own state at that time

  function mergeRemote(raw) {
    const remote = parse(raw);
    if (raw === syncedRaw || !remote) return false;
    const base = parse(syncedRaw) ?? {};
    // Before merging, which may save other entries and so get back here
    syncedRaw = raw;
    const writeBack = merge(store, { base, local: parse(serialize(store.$state)), remote });
    if (writeBack) syncedText = null;
    return Boolean(writeBack);
  }

  function save() {
    pending = true;
    if (delay === 0) flush();
    else if (!timer) timer = setTimeout(flush, delay);
  }

  function flush() {
    clearTimeout(timer);
    timer = null;
    if (!pending) return;
    const raw = read(key);
    mergeRemote(raw);
    const text = serialize(store.$state);
    if (text !== syncedText || raw === null) {
      try {
        localStorage.setItem(key, text);
      } catch {
        failedKeys.add(key); // `pending` stays set, so the next successful write retries
        failedWrites.value += 1;
        return;
      }
      syncedRaw = text;
      syncedText = text;
    }
    pending = false;
    failedKeys.delete(key);
    // This write may have freed the space that another one was missing
    adapters.filter((other) => failedKeys.has(other.key)).forEach((other) => other.flush());
  }

  function onRemoteChange() {
    if (!store) return;
    if (mergeRemote(read(key))) save();
    // With unsaved changes the merged state is written with them; otherwise it is in sync.
    else if (!pending) syncedText = serialize(store.$state);
  }

  const adapter = {
    key,
    flush,
    save,
    isSaved: () => !pending,
    onRemoteChange,
    attach(target) {
      store = target;
      const persist = store.$persist;
      store.$persist = () => {
        persist();
        flush();
      };
    },
    options: {
      key,
      // Serializing is left to flush(), which runs once per batch
      serializer: { serialize: (state) => state, deserialize: (state) => state },
      storage: {
        getItem() {
          clearTimeout(timer);
          timer = null;
          pending = false;
          syncedText = null;
          failedKeys.delete(key);
          syncedRaw = read(key);
          return parse(syncedRaw);
        },
        setItem: save,
      },
    },
  };
  adapters.push(adapter);
  return adapter;
}

export function flushSyncedStorage() {
  adapters.forEach((adapter) => adapter.flush());
}

/**
 * Three-way merge of two lists by id. A deletion on either side wins, so an item that one
 * tab removed does not come back from the other.
 *
 * @param {Object} options
 * @param {Object[]} options.base Items both sides started from (parsed)
 * @param {Object[]} options.local This tab's items as they would be stored (parsed)
 * @param {Object[]} options.live The same items as held in the store
 * @param {Object[]} options.remote The other tab's items (parsed)
 * @param {Function} options.idOf (item) => id
 * @param {Function} [options.adopt] (remoteItem, liveItem?) => item for the store
 * @param {Function} [options.combine] (liveItem, remoteItem) => item when both changed it
 * @param {boolean} [options.newestFirst] Put this tab's additions first instead of last
 */
export function mergeById({
  base,
  local,
  live,
  remote,
  idOf,
  adopt = (item) => item,
  combine = (mine) => mine,
  newestFirst = false,
}) {
  const byId = (items) => new Map(storedItems(items).map((item) => [idOf(item), item]));
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const [baseById, localById, liveById, remoteById] = [base, local, live, remote].map(byId);

  const shared = [...remoteById].flatMap(([id, theirs]) => {
    const known = baseById.get(id);
    const mine = liveById.get(id);
    if (!mine) return known ? [] : [adopt(theirs)];
    if (same(theirs, known) || same(theirs, localById.get(id))) return [mine];
    return [same(localById.get(id), known) ? adopt(theirs, mine) : combine(mine, theirs)];
  });
  const added = [...liveById]
    .filter(([id]) => !remoteById.has(id) && !baseById.has(id))
    .map(([, item]) => item);
  return newestFirst ? [...added, ...shared] : [...shared, ...added];
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', (event) => {
    adapters.find(({ key }) => key === event.key)?.onRemoteChange();
  });
  // The last chance to write a pending batch; mobile browsers may send only one of these
  window.addEventListener('pagehide', flushSyncedStorage);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flushSyncedStorage();
  });
}
