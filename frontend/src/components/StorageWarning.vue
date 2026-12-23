<template>
  <v-alert
    v-model="visible"
    type="warning"
    variant="tonal"
    density="compact"
    closable
    tile
    :close-label="$t('common.dismiss')"
    :title="$t('storageWarning.title')"
    :text="$t('storageWarning.text')"
    data-testid="storage-warning"
    class="storage-warning"
  />
</template>

<script setup>
import { ref, watch } from 'vue';
import { storageFailed } from '../stores/syncedStorage';

const visible = ref(false);
watch(storageFailed, (failed) => (visible.value = failed), { immediate: true });
</script>

<style scoped>
/* The page is a flex column that would otherwise squash the warning */
.storage-warning {
  flex: none;
}
</style>
