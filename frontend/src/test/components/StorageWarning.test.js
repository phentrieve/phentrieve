import { describe, expect, it, vi } from 'vitest';
import { mount } from '@vue/test-utils';
import { nextTick, ref } from 'vue';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import en from '../../locales/en.json';

const { storageFailed } = vi.hoisted(() => ({ storageFailed: { current: null } }));
vi.mock('../../stores/syncedStorage', () => {
  storageFailed.current = ref(false);
  return { storageFailed: storageFailed.current };
});
import StorageWarning from '../../components/StorageWarning.vue';

describe('StorageWarning', () => {
  it('is shown while data cannot be saved, and again for a new failure after dismissal', async () => {
    const wrapper = mount(StorageWarning, {
      global: {
        plugins: [
          createVuetify({ components, directives }),
          createI18n({ legacy: false, locale: 'en', messages: { en } }),
        ],
      },
    });
    const alert = () => wrapper.find('[role="alert"]');
    const setFailed = (value) => {
      storageFailed.current.value = value;
      return nextTick().then(nextTick);
    };
    expect(alert().exists()).toBe(false);

    await setFailed(true);
    expect(alert().text()).toContain('will be lost when you reload');
    await wrapper.get('button').trigger('click');
    expect(alert().exists()).toBe(false);

    await setFailed(false);
    await setFailed(true);
    expect(alert().exists()).toBe(true);
    await setFailed(false);
    expect(alert().exists()).toBe(false);
  });
});
