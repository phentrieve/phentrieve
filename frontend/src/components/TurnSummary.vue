<template>
  <button
    type="button"
    class="turn-summary"
    data-testid="turn-summary"
    :aria-expanded="open ? 'true' : 'false'"
    :title="$t(open ? 'queryInterface.turn.collapse' : 'queryInterface.turn.expand')"
    @click="$emit('toggle')"
  >
    <v-icon size="small" :color="item.error ? 'error' : 'primary'">{{ icon }}</v-icon>
    <span class="turn-summary__text">{{ summary }}</span>
    <span class="turn-summary__meta text-caption">
      {{
        item.error
          ? $t('queryInterface.turn.failed')
          : $t('queryInterface.turn.results', { count: resultCount }, resultCount)
      }}
      <time v-if="item.timestamp" :datetime="item.timestamp">· {{ time }}</time>
    </span>
    <v-icon size="small">{{ open ? 'mdi-chevron-up' : 'mdi-chevron-down' }}</v-icon>
  </button>
</template>

<script setup>
import { computed } from 'vue';
import { useI18n } from 'vue-i18n';
import {
  deriveFindingsFromAnnotations,
  seedAnnotationsFromResponse,
  summarizeDocumentQuery,
} from '../composables/useUserNoteAnnotations';
import { useFullTextCurationStore } from '../stores/fullTextCuration';
import { normalizeAssertionStatus, otherPersonLabelKey } from '../utils/assertion';

const SUMMARY_TERMS = 4;

// One line for an older turn, in place of its full (and expensive) rendering.
const props = defineProps({
  item: { type: Object, required: true },
  text: { type: String, default: '' },
  open: { type: Boolean, default: false },
});

defineEmits(['toggle']);

const { locale, t } = useI18n();
const curationStore = useFullTextCurationStore();

// The findings as { name, status }: the curated ones, as in the opened turn, or the query hits
const findings = computed(() => {
  const { id, type, response } = props.item;
  if (type !== 'textProcess') {
    const status = normalizeAssertionStatus(response?.query_assertion_status);
    return (response?.results ?? []).map(({ label }) => ({ name: label, status }));
  }
  return deriveFindingsFromAnnotations(
    curationStore.isSeeded(id)
      ? curationStore.annotationsForTurn(id)
      : seedAnnotationsFromResponse({ note: '', response })
  );
});

// After a reload the text is gone, and the notice in its place is the same for every turn
const summary = computed(() => {
  const named = findings.value.slice(0, SUMMARY_TERMS);
  if (props.text !== t('queryInterface.textNotStored') || named.length === 0) {
    return summarizeDocumentQuery(props.text);
  }
  const person = otherPersonLabelKey(props.item.response?.query_experiencer);
  return named
    .map(({ name, status }) => {
      const notes = [
        ...(person ? [t(person)] : []),
        ...(status === 'affirmed' ? [] : [t(`resultsDisplay.${status}`)]),
      ];
      return notes.length > 0 ? `${name} (${notes.join(', ')})` : name;
    })
    .join(', ');
});

const icon = computed(() => {
  if (props.item.error) return 'mdi-alert-circle-outline';
  return props.item.type === 'textProcess' ? 'mdi-file-document-outline' : 'mdi-magnify';
});

const resultCount = computed(() => findings.value.length);

const time = computed(() =>
  new Date(props.item.timestamp).toLocaleString(locale.value, {
    dateStyle: 'short',
    timeStyle: 'short',
  })
);
</script>

<style scoped>
.turn-summary {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  min-height: 40px;
  padding: 6px 12px;
  border: 1px solid rgba(var(--v-theme-on-surface), 0.12);
  border-radius: 12px;
  background: rgb(var(--v-theme-surface));
  color: rgba(var(--v-theme-on-surface), 0.87);
  text-align: start;
}

.turn-summary:hover {
  background: rgba(var(--v-theme-primary), 0.08);
}

.turn-summary:focus-visible {
  outline: 2px solid rgb(var(--v-theme-primary));
  outline-offset: 2px;
}

.turn-summary__text {
  flex: 1 1 auto;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.turn-summary__meta {
  flex-shrink: 0;
  color: rgba(var(--v-theme-on-surface), 0.7);
}

/* The time is the least useful part on a phone */
@media (max-width: 600px) {
  .turn-summary__meta time {
    display: none;
  }
}
</style>
