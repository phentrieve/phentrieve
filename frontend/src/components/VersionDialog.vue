<template>
  <v-dialog v-model="visible" max-width="400">
    <v-card>
      <v-card-title class="d-flex align-center">
        <v-icon class="mr-2">mdi-package-variant</v-icon>
        {{ $t('app.versionDialog.title') }}
        <v-spacer />
        <v-btn
          icon="mdi-refresh"
          variant="text"
          size="small"
          :aria-label="$t('app.versionDialog.refresh')"
          :loading="loadingVersions"
          @click="refreshVersions"
        />
      </v-card-title>

      <v-divider />

      <v-card-text>
        <!-- Connection Status -->
        <div class="mb-3">
          <v-chip :color="connected ? 'success' : 'error'" size="small" label>
            <v-icon size="small" start>
              {{ connected ? 'mdi-lan-connect' : 'mdi-lan-disconnect' }}
            </v-icon>
            {{ connected ? $t('app.versionDialog.apiOnline') : $t('app.versionDialog.apiOffline') }}
            <span v-if="connected && responseTime" class="ml-1"> ({{ responseTime }}ms) </span>
          </v-chip>
        </div>

        <!-- Frontend Version -->
        <v-list-item class="px-0">
          <template #prepend>
            <v-icon color="success">mdi-vuejs</v-icon>
          </template>
          <v-list-item-title>Frontend</v-list-item-title>
          <v-list-item-subtitle>{{ frontendVersion }} (Vue.js)</v-list-item-subtitle>
        </v-list-item>

        <!-- API Version -->
        <v-list-item class="px-0">
          <template #prepend>
            <v-icon color="primary">mdi-api</v-icon>
          </template>
          <v-list-item-title>API</v-list-item-title>
          <v-list-item-subtitle>{{ apiVersion }} (FastAPI)</v-list-item-subtitle>
        </v-list-item>

        <!-- CLI Version -->
        <v-list-item class="px-0">
          <template #prepend>
            <v-icon color="info">mdi-console</v-icon>
          </template>
          <v-list-item-title>CLI</v-list-item-title>
          <v-list-item-subtitle>{{ cliVersion }} (Python)</v-list-item-subtitle>
        </v-list-item>

        <v-divider class="my-2" />

        <!-- Environment -->
        <div class="d-flex align-center justify-space-between">
          <span class="text-caption">{{ $t('app.versionDialog.environment') }}:</span>
          <v-chip :color="getEnvironmentColor(environment)" size="small" label>
            {{ environment }}
          </v-chip>
        </div>
      </v-card-text>

      <v-card-actions>
        <v-spacer />
        <v-btn text @click="visible = false">{{ $t('common.close') }}</v-btn>
      </v-card-actions>
    </v-card>
  </v-dialog>
</template>

<script setup>
import { computed, onMounted } from 'vue';
import { useVersionCheck } from '../composables/useVersionCheck';
import { useApiHealth } from '../services/api-health';

const props = defineProps({ modelValue: { type: Boolean, default: false } });
const emit = defineEmits(['update:modelValue']);

const visible = computed({
  get: () => props.modelValue,
  set: (value) => emit('update:modelValue', value),
});

const { frontendVersion, apiVersion, cliVersion, environment, loadingVersions, refreshVersions } =
  useVersionCheck();
const { connected, responseTime } = useApiHealth();

onMounted(() => refreshVersions());

function getEnvironmentColor(env) {
  switch (env) {
    case 'production':
      return 'success';
    case 'staging':
      return 'warning';
    case 'development':
      return 'info';
    default:
      return 'default';
  }
}
</script>
