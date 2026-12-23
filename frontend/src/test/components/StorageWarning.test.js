import { afterEach, describe, expect, it, vi } from 'vitest';
import { mount } from '@vue/test-utils';
import { nextTick } from 'vue';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import en from '../../locales/en.json';
import StorageWarning from '../../components/StorageWarning.vue';
import { createSyncedStorage } from '../../stores/syncedStorage';

afterEach(() => vi.unstubAllGlobals());

describe('StorageWarning', () => {
  it('is shown while data cannot be saved, and again after a dismissal if that goes on', async () => {
    let full = true;
    vi.stubGlobal('localStorage', {
      getItem: () => null,
      setItem: () => {
        if (full) throw new DOMException('full', 'QuotaExceededError');
      },
    });
    const storage = createSyncedStorage({ key: 'x', serialize: JSON.stringify, merge: () => {} });
    storage.attach({ $state: {}, $persist: () => {} });
    const mountOne = () =>
      mount(StorageWarning, {
        global: {
          plugins: [
            createVuetify({ components, directives }),
            createI18n({ legacy: false, locale: 'en', messages: { en } }),
          ],
        },
      });
    const wrappers = [mountOne(), mountOne()];
    const shown = () => wrappers.map((wrapper) => wrapper.find('[role="alert"]').exists());
    const save = () => {
      storage.save();
      return nextTick();
    };
    expect(shown()).toEqual([false, false]);

    await save();
    expect(shown()).toEqual([true, true]);
    expect(wrappers[0].text()).toContain('will be lost when you reload');
    await wrappers[0].get('button').trigger('click');
    expect(shown()).toEqual([false, false]);

    await save();
    expect(shown()).toEqual([true, true]);
    full = false;
    await save();
    expect(shown()).toEqual([false, false]);
  });
});
