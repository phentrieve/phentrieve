<template>
  <v-alert
    :model-value="storageWarningVisible"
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
    @update:model-value="dismissStorageWarning"
  />
</template>

<script setup>
import { dismissStorageWarning, storageWarningVisible } from '../stores/syncedStorage';
</script>

<style scoped>
/* The page is a flex column that would otherwise squash the warning */
.storage-warning {
  flex: none;
}
</style>
