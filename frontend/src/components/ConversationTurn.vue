<template>
  <div data-testid="conversation-turn">
    <TurnSummary
      v-if="collapsible"
      :item="item"
      :text="text"
      :open="open"
      :class="{ 'mb-2': open }"
      @toggle="$emit('toggle')"
    />
    <template v-if="open">
      <div class="user-query d-flex">
        <v-tooltip
          location="top"
          :text="$t('queryInterface.accessibility.userInput')"
          :aria-label="$t('queryInterface.accessibility.userInput')"
        >
          <template #activator="{ props }">
            <v-avatar v-bind="props" color="primary" size="36" class="mt-1 mr-2">
              <span class="white--text">U</span>
            </v-avatar>
          </template>
        </v-tooltip>
        <div
          :class="
            item.type === 'textProcess' ? 'query-bubble query-bubble--document' : 'query-bubble'
          "
        >
          <template v-if="item.type === 'textProcess'">
            <FullTextNoteCurator
              :item="item"
              :note-text="text"
              :expanded="noteExpanded"
              :active-phenotype-id="hoveredPhenotypeId"
              :query-options="queryOptions"
              @toggle="$emit('toggle-note')"
              @hover="onNoteHover"
              @clear-hover="hoveredPhenotypeId = null"
              @add-to-collection="$emit('add-to-collection', $event)"
            />
          </template>
          <p v-else class="mb-0" style="white-space: pre-wrap">
            {{ text }}
          </p>
        </div>
      </div>

      <div v-if="item.loading || item.response || item.error" class="bot-response d-flex mt-2">
        <v-tooltip
          location="top"
          :text="$t('queryInterface.accessibility.response')"
          :aria-label="$t('queryInterface.accessibility.response')"
        >
          <template #activator="{ props }">
            <v-avatar v-bind="props" color="info" size="36" class="mt-1 mr-2">
              <v-icon color="white"> mdi-robot-outline </v-icon>
            </v-avatar>
          </template>
        </v-tooltip>
        <div class="response-bubble">
          <v-progress-circular v-if="item.loading" indeterminate color="primary" size="24" />

          <ResultsDisplay
            v-else-if="item.error"
            :key="'results-' + item.id"
            :response-data="item.response"
            :result-type="item.type"
            :turn-id="item.id"
            :error="item.error"
            :collected-phenotypes="collectedPhenotypes"
            @add-to-collection="$emit('add-to-collection', $event)"
          />

          <FullTextResponseReceipt
            v-else-if="item.type === 'textProcess'"
            :item="item"
            :note-text="text"
            :collected-phenotypes="collectedPhenotypes"
            :hovered-phenotype-id="hoveredPhenotypeId"
            @add-to-collection="$emit('add-to-collection', $event)"
            @add-all-to-collection="$emit('add-all-to-collection', $event)"
            @hover-phenotype="hoveredPhenotypeId = $event"
            @clear-hover="hoveredPhenotypeId = null"
          />

          <ResultsDisplay
            v-else
            :key="'results-' + item.id"
            :response-data="item.response"
            :result-type="item.type"
            :turn-id="item.id"
            :error="item.error"
            :collected-phenotypes="collectedPhenotypes"
            @add-to-collection="$emit('add-to-collection', $event)"
          />
        </div>
      </div>
    </template>
  </div>
</template>

<script setup>
import { ref } from 'vue';
import FullTextNoteCurator from './FullTextNoteCurator.vue';
import FullTextResponseReceipt from './FullTextResponseReceipt.vue';
import ResultsDisplay from './ResultsDisplay.vue';
import TurnSummary from './TurnSummary.vue';

// One query or note and its response.
defineProps({
  item: { type: Object, required: true },
  // The submitted text as shown to the user
  text: { type: String, default: '' },
  collapsible: { type: Boolean, default: false },
  open: { type: Boolean, default: true },
  noteExpanded: { type: Boolean, default: false },
  queryOptions: { type: Object, default: () => ({}) },
  collectedPhenotypes: { type: Array, default: () => [] },
});

defineEmits(['toggle', 'toggle-note', 'add-to-collection', 'add-all-to-collection']);

// Links the marks in the note with the rows of the findings list
const hoveredPhenotypeId = ref(null);

function onNoteHover(termIds) {
  if (Array.isArray(termIds) && termIds.length > 0) hoveredPhenotypeId.value = termIds[0];
}
</script>

<style scoped>
.query-bubble--document {
  padding: 12px 14px;
}

.query-bubble {
  background-color: rgba(var(--v-theme-primary), 0.12);
  color: rgb(var(--v-theme-on-surface));
  border-radius: 18px 18px 18px 4px; /* Chat bubble style */
  padding: 10px 15px;
  max-width: 80%;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
}

.response-bubble {
  background-color: rgba(var(--v-theme-on-surface), 0.03);
  border: 1px solid rgba(var(--v-theme-on-surface), 0.08);
  border-radius: 18px 18px 4px 18px; /* Chat bubble style */
  padding: 10px 15px;
  width: 100%; /* Bot bubble can take more width */
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
}

.user-query {
  justify-content: flex-end;
  margin-left: auto;
} /* Align user to right */
.user-query .v-avatar {
  order: 1;
  margin-left: 8px;
  margin-right: 0;
} /* Avatar on right */
.user-query .query-bubble {
  order: 0;
}

.bot-response {
  justify-content: flex-start;
}
.bot-response .v-avatar {
  margin-right: 8px;
}
</style>
