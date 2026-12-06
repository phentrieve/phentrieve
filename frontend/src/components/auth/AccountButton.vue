<template>
  <div class="account-button">
    <!-- Signed out: subtle icon button -->
    <v-tooltip
      v-if="!authStore.isAuthenticated"
      location="bottom"
      :text="t('auth.account.loginRegister')"
      :aria-label="t('auth.account.loginRegister')"
    >
      <template #activator="{ props: tip }">
        <v-btn
          v-bind="tip"
          icon="mdi-account-outline"
          variant="text"
          size="small"
          :aria-label="t('auth.account.loginRegister')"
          @click="openDialog('login')"
        />
      </template>
    </v-tooltip>

    <!-- Signed in: avatar with menu -->
    <v-menu v-else location="bottom end" :close-on-content-click="false">
      <template #activator="{ props: menu }">
        <v-btn
          v-bind="menu"
          variant="text"
          density="comfortable"
          size="small"
          :aria-label="t('auth.account.account')"
        >
          <v-avatar size="28" :color="authStore.isVerified ? 'primary' : 'grey'">
            <span class="text-caption text-white">{{ initial }}</span>
          </v-avatar>
        </v-btn>
      </template>

      <v-card min-width="260">
        <v-card-text class="pb-1">
          <div class="text-caption text-medium-emphasis">{{ t('auth.account.signedInAs') }}</div>
          <div class="text-body-2 font-weight-medium text-truncate">{{ authStore.email }}</div>
          <v-chip
            :color="authStore.isVerified ? 'success' : 'warning'"
            size="x-small"
            label
            class="mt-2"
          >
            <v-icon start size="x-small">
              {{ authStore.isVerified ? 'mdi-check-decagram' : 'mdi-alert-circle-outline' }}
            </v-icon>
            {{ authStore.isVerified ? t('auth.account.verified') : t('auth.account.unverified') }}
          </v-chip>
        </v-card-text>

        <v-card-text v-if="quotaText" class="py-1 text-caption">
          <v-icon size="x-small" class="mr-1">mdi-lightning-bolt-outline</v-icon>
          {{ quotaText }}
        </v-card-text>

        <v-card-text
          v-if="resendStatus"
          role="status"
          aria-live="polite"
          data-testid="resend-verification-status"
          class="py-1 text-caption"
          :class="resendStatus === 'sent' ? 'text-success' : 'text-error'"
        >
          {{
            resendStatus === 'sent'
              ? t('auth.account.verificationSent')
              : t('auth.account.verificationError')
          }}
        </v-card-text>

        <v-divider />
        <v-list density="compact" nav>
          <v-list-item
            v-if="!authStore.isVerified"
            data-testid="resend-verification-btn"
            prepend-icon="mdi-email-fast-outline"
            :title="t('auth.account.resendVerification')"
            :disabled="resending"
            @click="resendVerification"
          />
          <v-list-item
            prepend-icon="mdi-logout"
            :title="t('auth.account.logout')"
            @click="logout"
          />
        </v-list>
      </v-card>
    </v-menu>

    <AuthDialog v-model="dialogOpen" :initial-mode="dialogMode" @authenticated="onAuthenticated" />
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue';
import { useI18n } from 'vue-i18n';
import { useAuthStore } from '../../stores/auth';
import { logService } from '../../services/logService';
import AuthDialog from './AuthDialog.vue';

const { t } = useI18n();
const authStore = useAuthStore();

const dialogOpen = ref(false);
const dialogMode = ref('login');
const resending = ref(false);
const resendStatus = ref(null); // null | 'sent' | 'error'

const initial = computed(() => (authStore.email ? authStore.email[0].toUpperCase() : '?'));

const quotaText = computed(() => {
  const q = authStore.quota;
  if (!q || q.enforced === false) return '';
  return t('auth.account.quotaToday', {
    remaining: q.quota_remaining,
    limit: q.quota_limit,
  });
});

function openDialog(mode) {
  dialogMode.value = mode;
  dialogOpen.value = true;
}

// Allow other components to request the dialog via a window event.
function handleOpenEvent(event) {
  openDialog(event?.detail?.mode || 'login');
}

watch(
  () => authStore.isAuthenticated,
  (authenticated) => {
    resendStatus.value = null;
    if (authenticated) {
      authStore.fetchQuota();
    }
  },
  { immediate: true }
);

onMounted(() => {
  window.addEventListener('phentrieve:open-auth', handleOpenEvent);
});

onBeforeUnmount(() => {
  window.removeEventListener('phentrieve:open-auth', handleOpenEvent);
});

async function onAuthenticated() {
  await authStore.fetchQuota();
}

async function resendVerification() {
  if (!authStore.email || resending.value) return;
  resending.value = true;
  resendStatus.value = null;
  try {
    await authStore.resendVerification(authStore.email);
    resendStatus.value = 'sent';
  } catch (error) {
    resendStatus.value = 'error';
    logService.debug('Resend verification request failed', {
      message: error?.message,
    });
  } finally {
    resending.value = false;
  }
}

async function logout() {
  await authStore.logout();
}

defineExpose({ openDialog });
</script>
