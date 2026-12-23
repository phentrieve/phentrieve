import { describe, it, expect, afterEach } from 'vitest';
import { mount, flushPromises } from '@vue/test-utils';
import { nextTick } from 'vue';
import { createPinia, setActivePinia } from 'pinia';
import { createVuetify } from 'vuetify';
import * as components from 'vuetify/components';
import * as directives from 'vuetify/directives';
import LogViewer from '../../components/LogViewer.vue';
import { useLogStore } from '../../stores/log';

let wrapper = null;

async function mountLogViewer() {
  const pinia = createPinia();
  setActivePinia(pinia);
  const vuetify = createVuetify({ components, directives });
  const host = {
    components: { LogViewer },
    template: '<v-layout><LogViewer /><v-main /></v-layout>',
  };

  wrapper = mount(host, {
    attachTo: document.body,
    global: {
      plugins: [pinia, vuetify],
      mocks: {
        $t: (key) => key,
      },
    },
  });

  const logStore = useLogStore();
  logStore.setViewerVisibility(true);
  await flushPromises();
  await nextTick();

  return { wrapper, logStore, logViewer: wrapper.findComponent(LogViewer) };
}

afterEach(() => {
  wrapper?.unmount();
  wrapper = null;
});

describe('LogViewer layering and Escape handling', () => {
  it('renders the drawer above the workspace and disease ranking panels', async () => {
    const { wrapper: hostWrapper } = await mountLogViewer();
    const drawer = hostWrapper.get('nav[aria-label="logViewer.title"]');

    expect(Number(drawer.element.style.zIndex)).toBe(1600);
    expect(Number(drawer.element.style.zIndex)).toBeGreaterThan(1510);
  });

  it('does not close the viewer on Escape while the config dialog is open', async () => {
    const { logStore, logViewer } = await mountLogViewer();
    logViewer.vm.showConfigDialog = true;
    await nextTick();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await nextTick();

    expect(logStore.isViewerVisible).toBe(true);
  });

  it('does not close the viewer on Escape while the log level menu is open', async () => {
    const { logStore, logViewer } = await mountLogViewer();
    logViewer.vm.levelMenuOpen = true;
    await nextTick();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await nextTick();

    expect(logStore.isViewerVisible).toBe(true);
  });

  it('closes the viewer on Escape when no nested dialog or menu is open', async () => {
    const { logStore } = await mountLogViewer();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await nextTick();

    expect(logStore.isViewerVisible).toBe(false);
  });
});
