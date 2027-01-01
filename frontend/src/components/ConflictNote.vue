<template>
  <div
    v-if="reports.length > 0"
    class="conflict-note text-caption d-flex align-center"
    data-testid="conflict-note"
  >
    <v-icon size="small" color="warning" class="mr-1">mdi-alert-circle-outline</v-icon>
    <span>{{ $t('resultsDisplay.conflictingReports', { reports: summary($t) }) }}</span>
  </div>
</template>

<script setup>
// Shown when the text reports one term with different assertions: the finding carries
// the leading one, this line names the others.
const props = defineProps({
  // [{ status, temporality }], see utils/assertion
  reports: { type: Array, default: () => [] },
});

function summary(t) {
  return props.reports
    .map(({ status, temporality }) => {
      const label = t(`resultsDisplay.${status}`);
      return temporality ? `${label} (${t(`resultsDisplay.${temporality}`)})` : label;
    })
    .join(', ');
}
</script>

<style scoped>
.conflict-note {
  white-space: normal;
  color: rgba(var(--v-theme-on-surface), 0.87);
}
</style>
