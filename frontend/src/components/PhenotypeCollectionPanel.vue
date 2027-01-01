<template>
  <div>
    <!-- Floating action button for collection panel -->
    <v-tooltip
      location="left"
      :text="$t('queryInterface.phenotypeCollection.aria.openPanel')"
      :aria-label="$t('queryInterface.phenotypeCollection.aria.openPanel')"
    >
      <template #activator="{ props }">
        <v-btn
          v-bind="props"
          class="collection-fab collection-fab-position"
          color="secondary"
          icon
          position="fixed"
          location="bottom right"
          size="large"
          elevation="3"
          :aria-label="$t('queryInterface.phenotypeCollection.aria.openPanel')"
          data-testid="case-workspace-open-button"
          data-tutorial-step="collection-fab"
          @click="$emit('toggle-panel')"
        >
          <v-badge :content="phenotypes.length" :model-value="phenotypes.length > 0" color="error">
            <v-icon>mdi-format-list-checks</v-icon>
          </v-badge>
        </v-btn>
      </template>
    </v-tooltip>

    <!-- Collection Panel: modal with scrim below md, beside the results from md up (#464) -->
    <v-navigation-drawer
      :model-value="panelOpen"
      location="right"
      width="400"
      mobile-breakpoint="md"
      disable-resize-watcher
      style="z-index: 1500"
      :aria-label="$t('queryInterface.phenotypeCollection.aria.panel')"
      data-testid="case-workspace-drawer"
      @update:model-value="$emit('update:panelOpen', $event)"
      @keydown.esc="$emit('update:panelOpen', false)"
    >
      <v-list-item class="pl-2 pr-1">
        <v-list-item-title class="text-h6" data-testid="case-workspace-title">
          {{ $t('queryInterface.phenotypeCollection.title') }}
        </v-list-item-title>
        <template #append>
          <v-btn
            icon
            :aria-label="$t('queryInterface.phenotypeCollection.close')"
            data-testid="case-workspace-close-button"
            variant="text"
            density="compact"
            @click="$emit('toggle-panel')"
          >
            <v-icon>mdi-close</v-icon>
          </v-btn>
        </template>
      </v-list-item>

      <v-divider />

      <!-- On small screens the open panel covers the one of the page -->
      <StorageWarning v-if="$vuetify.display.smAndDown" />

      <v-list v-if="phenotypes.length > 0" class="pt-0">
        <v-list-subheader>
          {{
            $t('queryInterface.phenotypeCollection.count', {
              count: phenotypes.length,
            })
          }}
        </v-list-subheader>

        <v-list-item
          v-for="(phenotype, index) in phenotypes"
          :key="phenotype.hpo_id + '-' + index"
          density="compact"
          class="py-1"
        >
          <v-list-item-title>
            <strong>{{ phenotype.hpo_id }}</strong>
            <v-chip
              size="x-small"
              class="ml-2"
              :color="assertionChipColor(phenotype.assertion_status)"
              label
              variant="flat"
            >
              {{ assertionStatusLabel(phenotype.assertion_status) }}
            </v-chip>
            <v-chip
              v-if="phenotype.temporality === 'historical'"
              size="x-small"
              class="ml-1"
              label
              variant="outlined"
            >
              {{ $t('resultsDisplay.historical') }}
            </v-chip>
          </v-list-item-title>
          <v-list-item-subtitle class="wrap-text">
            {{ phenotype.label }}
          </v-list-item-subtitle>
          <ModifierChips
            v-if="phenotype.modifiers && phenotype.modifiers.length > 0"
            :modifiers="phenotype.modifiers"
            class="mt-1"
          />
          <ConflictNote :reports="phenotype.also_reported" class="mt-1" />

          <template #append>
            <v-tooltip
              :text="assertionToggleText(phenotype.assertion_status)"
              location="start"
              :aria-label="assertionToggleText(phenotype.assertion_status)"
            >
              <template #activator="{ props }">
                <v-btn
                  v-bind="props"
                  :icon="
                    isNegatedStatus(phenotype.assertion_status)
                      ? 'mdi-check-circle-outline'
                      : 'mdi-close-circle-outline'
                  "
                  variant="text"
                  density="compact"
                  :color="isNegatedStatus(phenotype.assertion_status) ? 'success' : 'error'"
                  class="mr-0"
                  :aria-label="
                    $t('queryInterface.phenotypeCollection.aria.toggleAssertion', {
                      label: phenotype.label,
                      id: phenotype.hpo_id,
                    })
                  "
                  @click="$emit('toggle-assertion', index)"
                />
              </template>
            </v-tooltip>
            <v-btn
              icon="mdi-delete-outline"
              variant="text"
              density="compact"
              color="grey-darken-1"
              :aria-label="
                $t('queryInterface.phenotypeCollection.aria.removeItem', {
                  label: phenotype.label,
                  id: phenotype.hpo_id,
                })
              "
              @click="$emit('remove', index)"
            />
          </template>
        </v-list-item>
      </v-list>

      <v-sheet v-else class="pa-4 text-center">
        <v-icon size="x-large" color="grey-darken-1" class="mb-2"> mdi-tray-plus </v-icon>
        <div class="text-body-1 text-medium-emphasis">
          {{ $t('queryInterface.phenotypeCollection.empty') }}
        </div>
        <div class="text-caption text-medium-emphasis mt-2">
          {{ $t('queryInterface.phenotypeCollection.instructions') }}
          <v-icon size="small"> mdi-plus-circle-outline </v-icon>
        </div>
      </v-sheet>

      <v-divider class="mt-4" />
      <v-list-subheader>
        {{ $t('queryInterface.phenotypeCollection.subjectInfoHeader') }}
      </v-list-subheader>
      <div class="pa-3">
        <v-tooltip
          location="bottom"
          :text="$t('queryInterface.tooltips.subjectId')"
          :aria-label="$t('queryInterface.tooltips.subjectId')"
        >
          <template #activator="{ props }">
            <v-text-field
              v-bind="props"
              :model-value="subjectId"
              density="compact"
              variant="outlined"
              hide-details="auto"
              class="mb-3"
              :aria-label="$t('queryInterface.phenotypeCollection.aria.subjectId')"
              bg-color="surface"
              color="primary"
              @update:model-value="$emit('update:subjectId', $event)"
            >
              <template #label>
                <span class="text-caption">{{
                  $t('queryInterface.phenotypeCollection.subjectId')
                }}</span>
              </template>
            </v-text-field>
          </template>
        </v-tooltip>

        <v-tooltip
          location="bottom"
          :text="$t('queryInterface.tooltips.sex')"
          :aria-label="$t('queryInterface.tooltips.sex')"
        >
          <template #activator="{ props }">
            <v-select
              v-bind="props"
              :model-value="sex"
              :items="sexOptions"
              item-title="title"
              item-value="value"
              density="compact"
              variant="outlined"
              hide-details="auto"
              class="mb-3"
              clearable
              :aria-label="$t('queryInterface.phenotypeCollection.aria.sex')"
              bg-color="surface"
              color="primary"
              @update:model-value="$emit('update:sex', $event)"
            >
              <template #label>
                <span class="text-caption">{{ $t('queryInterface.phenotypeCollection.sex') }}</span>
              </template>
            </v-select>
          </template>
        </v-tooltip>

        <v-tooltip
          location="bottom"
          :text="$t('queryInterface.tooltips.dateOfBirth')"
          :aria-label="$t('queryInterface.tooltips.dateOfBirth')"
        >
          <template #activator="{ props }">
            <v-text-field
              v-bind="props"
              :model-value="dateOfBirth"
              placeholder="YYYY-MM-DD"
              density="compact"
              variant="outlined"
              hide-details="auto"
              class="mb-3"
              clearable
              type="date"
              :aria-label="$t('queryInterface.phenotypeCollection.aria.dateOfBirth')"
              bg-color="surface"
              color="primary"
              @update:model-value="$emit('update:dateOfBirth', $event)"
            >
              <template #label>
                <span class="text-caption">{{
                  $t('queryInterface.phenotypeCollection.dateOfBirth')
                }}</span>
              </template>
            </v-text-field>
          </template>
        </v-tooltip>
      </div>

      <template #append>
        <v-divider />
        <div class="pa-3">
          <v-btn
            v-if="rankingAvailable"
            ref="rankDiseasesBtn"
            block
            color="secondary"
            class="mb-2"
            prepend-icon="mdi-database-search-outline"
            :disabled="presentIds.length === 0"
            :aria-expanded="Boolean(rankingStore?.panelOpen)"
            data-testid="collection-rank-diseases"
            @click="openRanking"
          >
            {{ $t('diseaseRanking.open') }}
          </v-btn>
          <v-btn
            block
            color="primary"
            class="mb-2"
            prepend-icon="mdi-download-box-outline"
            :disabled="phenotypes.length === 0"
            :aria-label="$t('queryInterface.phenotypeCollection.aria.exportPhenopacket')"
            @click="$emit('export-json')"
          >
            {{ $t('queryInterface.phenotypeCollection.exportPhenopacket') }}
          </v-btn>
          <div
            v-if="leftOutOfPhenopacket.length > 0"
            class="text-caption mb-2"
            data-testid="phenopacket-left-out"
          >
            {{
              $t('queryInterface.phenotypeCollection.leftOutOfPhenopacket', {
                terms: leftOutOfPhenopacket.join(', '),
              })
            }}
          </div>
          <v-btn
            block
            variant="outlined"
            color="primary"
            class="mb-2"
            prepend-icon="mdi-text-box-outline"
            :disabled="phenotypes.length === 0"
            @click="$emit('export-text')"
          >
            {{ $t('queryInterface.phenotypeCollection.exportText') }}
          </v-btn>
          <v-btn
            block
            variant="outlined"
            color="primary"
            class="mb-2"
            prepend-icon="mdi-content-copy"
            :disabled="presentIds.length === 0"
            data-testid="collection-copy-ids"
            @click="copyIds"
          >
            {{
              copiedCount
                ? $t('queryInterface.phenotypeCollection.copied', { count: copiedCount })
                : $t('queryInterface.phenotypeCollection.copyIds')
            }}
          </v-btn>
          <v-btn
            block
            :variant="confirmingClear ? 'flat' : 'tonal'"
            color="error"
            prepend-icon="mdi-delete-sweep-outline"
            :disabled="phenotypes.length === 0"
            data-testid="collection-clear"
            @click="onClear"
          >
            {{
              confirmingClear
                ? $t('queryInterface.phenotypeCollection.clearConfirm')
                : $t('queryInterface.phenotypeCollection.clear')
            }}
          </v-btn>
        </div>
      </template>
    </v-navigation-drawer>
    <!-- Rendered only while open: a closed drawer is only translated by its own width and
         would sit over the case workspace (stacked beside it), blocking it (#557 review). -->
    <DiseaseRankingPanel
      v-if="rankingAvailable && rankingStore.panelOpen"
      :phenotypes="phenotypes"
    />
  </div>
</template>

<script>
/**
 * PhenotypeCollectionPanel - Case workspace drawer holding the collected HPO terms.
 * Extracted from QueryInterface.vue to reduce component complexity.
 */
import { getActivePinia } from 'pinia';
import DiseaseRankingPanel from './DiseaseRankingPanel.vue';
import ModifierChips from './ModifierChips.vue';
import ConflictNote from './ConflictNote.vue';
import StorageWarning from './StorageWarning.vue';
import {
  isAffirmed,
  isExcluded,
  normalizeAssertionStatus as normalizeStatus,
} from '../utils/assertion';
import { useDiseaseRankingStore } from '../stores/diseaseRanking';

export default {
  name: 'PhenotypeCollectionPanel',
  components: {
    StorageWarning,
    DiseaseRankingPanel,
    ModifierChips,
    ConflictNote,
  },
  props: {
    phenotypes: { type: Array, default: () => [] },
    panelOpen: { type: Boolean, default: false },
    subjectId: { type: String, default: '' },
    sex: { type: Number, default: null },
    dateOfBirth: { type: String, default: null },
    sexOptions: { type: Array, default: () => [] },
  },
  emits: [
    'toggle-panel',
    'update:panelOpen',
    'remove',
    'toggle-assertion',
    'export-text',
    'export-json',
    'clear',
    'update:subjectId',
    'update:sex',
    'update:dateOfBirth',
  ],
  setup() {
    // Disease ranking is optional (server flag); without an active Pinia it stays hidden.
    const pinia = getActivePinia();
    return { rankingStore: pinia ? useDiseaseRankingStore(pinia) : null };
  },
  data() {
    return { confirmingClear: false, copiedCount: 0 };
  },
  computed: {
    rankingAvailable() {
      return Boolean(this.rankingStore?.available);
    },
    // Only affirmed terms belong in a bare ID list (read as "present" by tools like Exomiser)
    presentIds() {
      return this.phenotypes.filter((p) => isAffirmed(p.assertion_status)).map((p) => p.hpo_id);
    },
    // As in exportAsPhenopacket: a feature is either observed or excluded
    leftOutOfPhenopacket() {
      return this.phenotypes
        .filter(({ assertion_status: s }) => !isAffirmed(s) && !isExcluded(s))
        .map(({ label, hpo_id }) => label || hpo_id);
    },
  },
  watch: {
    // Ask the server about disease ranking only once the workspace is opened
    panelOpen: {
      immediate: true,
      handler(open) {
        if (open) this.rankingStore?.checkAvailability();
      },
    },
    'rankingStore.panelOpen'(open, wasOpen) {
      if (wasOpen && !open) {
        this.$nextTick(() => {
          this.$refs.rankDiseasesBtn?.$el?.focus?.();
        });
      }
    },
  },
  beforeUnmount() {
    clearTimeout(this.clearTimer);
    clearTimeout(this.copyTimer);
  },
  methods: {
    openRanking() {
      this.rankingStore?.open(this.phenotypes);
    },
    // Two-step clear: the first click arms, a second click within 4s clears
    onClear() {
      clearTimeout(this.clearTimer);
      if (this.confirmingClear) {
        this.confirmingClear = false;
        this.rankingStore?.clearCase();
        this.$emit('clear');
        return;
      }
      this.confirmingClear = true;
      this.clearTimer = setTimeout(() => (this.confirmingClear = false), 4000);
    },
    async copyIds() {
      const ids = this.presentIds;
      try {
        await navigator.clipboard.writeText(ids.join('\n'));
      } catch {
        return; // clipboard blocked (insecure context / permissions); exports still work
      }
      this.copiedCount = ids.length;
      clearTimeout(this.copyTimer);
      this.copyTimer = setTimeout(() => (this.copiedCount = 0), 2500);
    },
    isNegatedStatus(status) {
      return isExcluded(status);
    },
    assertionChipColor(status) {
      const normalized = this.normalizeAssertionStatus(status);
      if (normalized === 'negated') return 'warning';
      if (normalized === 'affirmed') return 'success';
      return 'blue-grey';
    },
    assertionToggleText(status) {
      return this.normalizeAssertionStatus(status) === 'negated'
        ? this.$t('queryInterface.phenotypeCollection.markPresent')
        : this.$t('queryInterface.phenotypeCollection.markExcluded');
    },
    normalizeAssertionStatus(status) {
      return normalizeStatus(status);
    },
    assertionStatusLabel(status) {
      const normalizedStatus = this.normalizeAssertionStatus(status);

      if (normalizedStatus === 'affirmed') {
        return this.$t('queryInterface.phenotypeCollection.assertionStatus.affirmed');
      }

      if (normalizedStatus === 'negated') {
        return this.$t('queryInterface.phenotypeCollection.assertionStatus.negated');
      }

      if (normalizedStatus === 'uncertain') {
        return this.$t('queryInterface.phenotypeCollection.assertionStatus.uncertain');
      }

      return this.$t('queryInterface.phenotypeCollection.assertionStatus.unknown');
    },
  },
};
</script>

<style scoped>
.collection-fab-position {
  margin: 16px;
  bottom: 72px !important;
  right: 16px !important;
  z-index: 1050;
}

.v-navigation-drawer .v-list-item-title {
  font-weight: 500;
}
.v-navigation-drawer .v-list-item-subtitle.wrap-text {
  white-space: normal;
  overflow: visible;
  text-overflow: clip;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  line-height: 1.3em;
  max-height: 3.9em;
}
.v-navigation-drawer .v-btn {
  text-transform: none;
}
</style>
