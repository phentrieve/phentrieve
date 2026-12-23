<template>
  <v-app class="app-container">
    <!-- Top-right actions; below the case workspace drawer (1500) so it never
         covers the drawer's close button -->
    <div class="top-actions d-flex align-center">
      <ThemeToggle />
      <AccountButton />
    </div>
    <v-main class="bg-background main-container">
      <StorageWarning class="page-storage-warning" />
      <router-view v-slot="{ Component }">
        <component :is="Component" />
      </router-view>
      <LogViewer v-if="logStore.isViewerVisible" />
    </v-main>

    <AppFooter
      @show-disclaimer="showDisclaimerDialog"
      @start-tutorial="startTutorial"
      @show-version="showVersionDialog = true"
    />

    <!-- Disclaimer Dialog -->
    <DisclaimerDialog
      v-model="disclaimerDialogVisible"
      @acknowledged="handleDisclaimerAcknowledged"
    />

    <!-- Tutorial Overlay -->
    <TutorialOverlay
      v-if="tutorialVisible"
      :visible="tutorialVisible"
      @update:visible="tutorialVisible = $event"
    />

    <VersionDialog v-model="showVersionDialog" />
  </v-app>
</template>

<script>
import { defineAsyncComponent } from 'vue';
import { useDisclaimerStore } from './stores/disclaimer';
import { useLogStore } from './stores/log';
import { logService } from './services/logService';
import { tutorialService } from './services/tutorialService';
import { useApiHealth } from './services/api-health';
import { useTutorialSteps } from './composables/useTutorialSteps';
import AppFooter from './components/AppFooter.vue';
import DisclaimerDialog from './components/DisclaimerDialog.vue';
import ThemeToggle from './components/ThemeToggle.vue';
import StorageWarning from './components/StorageWarning.vue';
import VersionDialog from './components/VersionDialog.vue';
import AccountButton from './components/auth/AccountButton.vue';
import { useAuthStore } from './stores/auth';

const LogViewer = defineAsyncComponent(() => import('./components/LogViewer.vue'));
const TutorialOverlay = defineAsyncComponent(() => import('./components/TutorialOverlay.vue'));

export default {
  name: 'App',
  components: {
    AppFooter,
    DisclaimerDialog,
    LogViewer,
    ThemeToggle,
    StorageWarning,
    TutorialOverlay,
    AccountButton,
    VersionDialog,
  },
  setup() {
    return useTutorialSteps();
  },
  data() {
    return {
      disclaimerDialogVisible: false,
      tutorialVisible: false,
      showVersionDialog: false,
    };
  },
  computed: {
    disclaimerStore() {
      return useDisclaimerStore();
    },
    logStore() {
      return useLogStore();
    },
    authStore() {
      return useAuthStore();
    },
  },
  created() {
    logService.info('App component created');

    // Store state is automatically hydrated by pinia-plugin-persistedstate
    logService.debug('Disclaimer store state', {
      isAcknowledged: this.disclaimerStore.isAcknowledged,
      acknowledgedVersion: this.disclaimerStore.acknowledgedVersion,
      timestamp: this.disclaimerStore.acknowledgmentTimestamp,
    });

    // Show the disclaimer dialog if it has not been acknowledged
    if (!this.disclaimerStore.isCurrentVersionAcknowledged) {
      this.disclaimerDialogVisible = true;
      logService.info('Showing initial disclaimer dialog');
    }

    // Initialize tutorial steps
    this.initializeTutorialSteps();

    // Log application initialization
    logService.info('Application initialized');
  },
  mounted() {
    // Start API health monitoring
    const { startMonitoring } = useApiHealth();
    startMonitoring();
    logService.info('API health monitoring started');

    // Silently restore an existing session (refresh cookie -> access token).
    this.authStore.initialize();
  },
  beforeUnmount() {
    // Stop API health monitoring to prevent memory leaks
    const { stopMonitoring } = useApiHealth();
    stopMonitoring();
    logService.info('API health monitoring stopped');
  },
  methods: {
    showDisclaimerDialog() {
      logService.debug('Manual disclaimer dialog trigger');
      this.disclaimerDialogVisible = true;
    },
    handleDisclaimerAcknowledged() {
      logService.info('User acknowledged disclaimer');
      // Save the acknowledgment to the store
      this.disclaimerStore.saveAcknowledgment();
    },
    startTutorial() {
      logService.info('Starting tutorial');

      // Set up handlers for tutorial completion
      tutorialService.onComplete(() => {
        // Add a slight delay before closing panels to ensure they're properly detected
        setTimeout(() => {
          if (!tutorialService.isRunning()) {
            this.closeAnyOpenPanels();
            this.tutorialVisible = false;
            logService.info('Tutorial completed and panels closed');
          }
        }, 300);
      });

      tutorialService.onSkip(() => {
        // Add a slight delay before closing panels to ensure they're properly detected
        setTimeout(() => {
          if (!tutorialService.isRunning()) {
            this.closeAnyOpenPanels();
            this.tutorialVisible = false;
            logService.info('Tutorial skipped and panels closed');
          }
        }, 300);
      });

      tutorialService.start();
      this.tutorialVisible = true;
    },
  },
};
</script>

<style>
/* Global styles */
html,
body {
  height: 100%;
  margin: 0;
  padding: 0;
}

.app-container {
  min-height: 100vh;
}

/* clip, not auto: the window scrolls, and an overflow container here would
   become the reference box for position: sticky (the search bar) and break it. */
.main-container {
  overflow: clip;
  display: flex;
  flex-direction: column;
  flex-grow: 1;
}
</style>

<style>
/* Global styles */

/* Keep clear of the floating actions */
.page-storage-warning {
  padding-right: 112px;
}

.top-actions {
  position: fixed;
  top: 8px;
  right: 12px;
  z-index: 1400;
  gap: 4px;
}
</style>
