import { logService } from '../services/logService';
import { tutorialService } from '../services/tutorialService';
import { useConversationStore } from '../stores/conversation';

/** Steps of the guided tour, and closing the panels that they open. */
export function useTutorialSteps() {
  const conversationStore = useConversationStore();

  function closeAnyOpenPanels() {
    try {
      // Close the collection panel via reactive state
      if (conversationStore.showCollectionPanel) {
        conversationStore.toggleCollectionPanel();
        logService.debug('Closed collection panel via store');
      }

      // Close advanced options panel via data attribute
      const advancedToggle = document.querySelector('[data-tutorial-step="advanced-options"]');
      if (advancedToggle) {
        const isExpanded = advancedToggle.getAttribute('aria-expanded') === 'true';
        if (isExpanded) {
          advancedToggle.click();
          logService.debug('Closed advanced options panel');
        }
      }
    } catch (err) {
      logService.error('Error closing panels', err);
    }
  }

  function initializeTutorialSteps() {
    const steps = [
      {
        element: '.search-container',
        titleKey: 'tutorial.step1.title',
        contentKey: 'tutorial.step1.content',
        position: 'bottom',
      },
      {
        element: '.search-input',
        titleKey: 'tutorial.step2.title',
        contentKey: 'tutorial.step2.content',
        position: 'bottom',
      },
      {
        element: '[data-tutorial-step="search-button"]',
        titleKey: 'tutorial.step3.title',
        contentKey: 'tutorial.step3.content',
        position: 'bottom',
      },
      {
        element: '.conversation-container',
        titleKey: 'tutorial.step4.title',
        contentKey: 'tutorial.step4.content',
        position: 'top',
      },
      {
        element: '[data-tutorial-step="advanced-options"]',
        titleKey: 'tutorial.step5.title',
        contentKey: 'tutorial.step5.content',
        position: 'bottom',
        preAction: () => {
          // Close advanced options if open
          const toggle = document.querySelector('[data-tutorial-step="advanced-options"]');
          if (toggle && toggle.getAttribute('aria-expanded') === 'true') {
            toggle.click();
          }
        },
      },
      {
        element: '[data-tutorial-step="collection-fab"]',
        titleKey: 'tutorial.step6.title',
        contentKey: 'tutorial.step6.content',
        position: 'left',
        preAction: () => {
          closeAnyOpenPanels();
        },
      },
      {
        element: '.v-navigation-drawer',
        titleKey: 'tutorial.step7.title',
        contentKey: 'tutorial.step7.content',
        position: 'left',
        preAction: () => {
          closeAnyOpenPanels();
          // Open collection panel via reactive state
          setTimeout(() => {
            if (!conversationStore.showCollectionPanel) {
              conversationStore.toggleCollectionPanel();
              logService.debug('Opened collection panel for tutorial');
            }
          }, 200);
        },
      },
      {
        element: '.v-footer',
        titleKey: 'tutorial.step8.title',
        contentKey: 'tutorial.step8.content',
        position: 'top',
        preAction: () => {
          closeAnyOpenPanels();
        },
      },
    ];

    tutorialService.initializeSteps(steps);
    logService.debug('Tutorial steps initialized', { stepCount: steps.length });
  }

  return { closeAnyOpenPanels, initializeTutorialSteps };
}
