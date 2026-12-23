import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import { mount, flushPromises } from '@vue/test-utils';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import { createI18n } from 'vue-i18n';
import en from '../../locales/en.json';
import ConversationSettings from '../../components/ConversationSettings.vue';
import { useConversationStore } from '../../stores/conversation';

const vuetify = createVuetify({ components, directives });
const i18n = createI18n({ legacy: false, locale: 'en', messages: { en } });
const TURNS = 20;

describe('ConversationSettings history length', () => {
  let store;
  let wrapper;

  beforeEach(async () => {
    const pinia = createPinia();
    setActivePinia(pinia);
    store = useConversationStore();
    for (let i = 0; i < TURNS; i += 1) store.addQuery({ query: `turn ${i}` });
    wrapper = mount(ConversationSettings, {
      attachTo: document.body,
      global: { plugins: [pinia, vuetify, i18n] },
    });
    await wrapper.get('button').trigger('click');
    await flushPromises();
  });

  afterEach(() => wrapper.unmount());

  const byId = (id) => document.querySelector(`[data-testid="${id}"]`);
  const field = () => byId('history-length-input').querySelector('input');
  async function type(value) {
    field().value = value;
    field().dispatchEvent(new Event('input'));
    await flushPromises();
  }
  async function blur() {
    field().dispatchEvent(new FocusEvent('focusout', { bubbles: true }));
    await flushPromises();
  }

  it('deletes nothing while a number is being typed', async () => {
    for (const partial of ['1', '10', '100']) {
      await type(partial);
      expect(store.queryHistory).toHaveLength(TURNS);
      expect(store.maxHistoryLength).toBe(50);
    }
    await blur();
    expect(store.maxHistoryLength).toBe(100);
    expect(store.queryHistory).toHaveLength(TURNS);
    expect(byId('confirm-trim')).toBeNull();
  });

  it('asks before a shorter history deletes turns, and keeps them on cancel', async () => {
    await type('1');
    field().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    await flushPromises();
    // clamped to 10, so 10 of the 20 turns would go
    expect(byId('confirm-trim').textContent).toContain('the 10 oldest entries');
    expect(store.queryHistory).toHaveLength(TURNS);

    byId('confirm-trim-cancel').click();
    await flushPromises();
    expect(store.maxHistoryLength).toBe(50);
    expect(store.queryHistory).toHaveLength(TURNS);
    expect(field().value).toBe('50');
  });

  it('trims after confirmation', async () => {
    await type('10');
    await blur();
    byId('confirm-trim-delete').click();
    await flushPromises();
    expect(store.maxHistoryLength).toBe(10);
    expect(store.queryHistory).toHaveLength(10);
  });

  it('clamps large values and ignores an empty field', async () => {
    await type('9999');
    await blur();
    expect(store.maxHistoryLength).toBe(200);
    await type('');
    await blur();
    expect(store.maxHistoryLength).toBe(200);
    expect(field().value).toBe('200');
  });

  it('applies the slider only when the drag ends', async () => {
    const slider = wrapper.findComponent({ name: 'VSlider' });
    await slider.vm.$emit('update:modelValue', 10);
    await slider.vm.$emit('update:modelValue', 120);
    expect(store.queryHistory).toHaveLength(TURNS);
    expect(store.maxHistoryLength).toBe(50);
    await slider.vm.$emit('end', 120);
    expect(store.maxHistoryLength).toBe(120);
  });
});
