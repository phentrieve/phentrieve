import { describe, it, expect, vi } from 'vitest';
import { mount, flushPromises } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createSyncedStorage } from '../../stores/syncedStorage';

const vuetify = createVuetify({ components, directives });

async function mountLegacyBridge({ locale = 'en', ...props } = {}) {
  const component = (await import('../../components/PhenotypeCollectionPanel.vue')).default;
  return mount(component, {
    props: {
      phenotypes: [],
      panelOpen: true,
      sexOptions: [],
      ...props,
    },
    global: {
      plugins: [vuetify],
      stubs: {
        'v-navigation-drawer': {
          template:
            '<div class="v-navigation-drawer-stub" :aria-label="$attrs[\'aria-label\']" :data-testid="$attrs[\'data-testid\']"><slot /><slot name="append" /></div>',
        },
      },
      mocks: {
        $i18n: { locale },
        $t: (key) => `legacy-copy:${locale}:${key}`,
      },
    },
  });
}

async function mountDrawerAtWidth(width) {
  vi.stubGlobal('innerWidth', width);
  const component = (await import('../../components/PhenotypeCollectionPanel.vue')).default;
  const host = {
    components: { PhenotypeCollectionPanel: component },
    template: '<v-layout><PhenotypeCollectionPanel :panel-open="true" /><v-main /></v-layout>',
  };
  const wrapper = mount(host, {
    attachTo: document.body,
    global: {
      plugins: [createVuetify({ components, directives })],
      mocks: { $i18n: { locale: 'en' }, $t: (key) => key },
    },
  });
  await flushPromises();
  vi.unstubAllGlobals();
  return wrapper;
}

describe('PhenotypeCollectionPanel drawer (#464)', () => {
  it('keeps the results usable next to the open workspace on desktop', async () => {
    const wrapper = await mountDrawerAtWidth(1280);
    const drawer = wrapper.get('[data-testid="case-workspace-drawer"]');

    expect(drawer.classes()).not.toContain('v-navigation-drawer--temporary');
    expect(document.querySelector('.v-navigation-drawer__scrim')).toBeNull();
    wrapper.unmount();
  });

  it('stays a modal drawer with a scrim on small screens', async () => {
    const wrapper = await mountDrawerAtWidth(600);

    expect(wrapper.get('[data-testid="case-workspace-drawer"]').classes()).toContain(
      'v-navigation-drawer--temporary'
    );
    expect(document.querySelector('.v-navigation-drawer__scrim')).not.toBeNull();
    wrapper.unmount();
  });
});

describe('PhenotypeCollectionPanel actions', () => {
  it('says so when the collection could not be saved', async () => {
    const wrapper = await mountLegacyBridge();
    expect(wrapper.find('[data-testid="storage-warning"]').exists()).toBe(false);

    vi.stubGlobal('localStorage', {
      getItem: () => null,
      setItem: () => {
        throw new DOMException('full', 'QuotaExceededError');
      },
    });
    const adapter = createSyncedStorage({
      key: 'collection-panel-test',
      serialize: JSON.stringify,
      merge: () => {},
    });
    adapter.attach({ $state: { phenotypes: [] }, $persist: () => {} });
    adapter.options.storage.setItem();
    await flushPromises();
    expect(wrapper.find('[data-testid="storage-warning"]').exists()).toBe(true);

    vi.unstubAllGlobals();
    adapter.options.storage.setItem();
    await flushPromises();
    expect(wrapper.find('[data-testid="storage-warning"]').exists()).toBe(false);
    localStorage.removeItem('collection-panel-test');
  });

  it('only clears the collection on a second click', async () => {
    const wrapper = await mountLegacyBridge({
      phenotypes: [{ hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'affirmed' }],
    });
    const clear = wrapper.get('[data-testid="collection-clear"]');

    await clear.trigger('click');
    expect(wrapper.emitted('clear')).toBeUndefined();
    expect(clear.text()).toContain('clearConfirm');

    await clear.trigger('click');
    expect(wrapper.emitted('clear')).toHaveLength(1);
  });

  it('copies only present HPO IDs', async () => {
    const writeText = vi.fn().mockResolvedValue();
    vi.stubGlobal('navigator', { clipboard: { writeText } });
    const wrapper = await mountLegacyBridge({
      phenotypes: [
        { hpo_id: 'HP:0001250', label: 'Seizure', assertion_status: 'affirmed' },
        { hpo_id: 'HP:0001263', label: 'Developmental delay', assertion_status: 'negated' },
        { hpo_id: 'HP:0004322', label: 'Short stature' },
      ],
    });

    await wrapper.get('[data-testid="collection-copy-ids"]').trigger('click');

    expect(writeText).toHaveBeenCalledWith('HP:0001250\nHP:0004322');
    vi.unstubAllGlobals();
  });

  it('takes the workspace labels from the locale files', async () => {
    const wrapper = await mountLegacyBridge({ locale: 'de' });
    const key = (k) => `legacy-copy:de:queryInterface.phenotypeCollection.${k}`;

    expect(wrapper.get('[data-testid="case-workspace-title"]').text()).toBe(key('title'));
    expect(wrapper.get('[data-testid="case-workspace-open-button"]').attributes('aria-label')).toBe(
      key('aria.openPanel')
    );
    expect(
      wrapper.get('[data-testid="case-workspace-close-button"]').attributes('aria-label')
    ).toBe(key('close'));
    expect(wrapper.get('[data-testid="case-workspace-drawer"]').attributes('aria-label')).toBe(
      key('aria.panel')
    );
  });
});
