<template>
  <div class="results-container">
    <!-- Regular Query Results Display -->
    <div
      v-if="
        resultType === 'query' &&
        responseData &&
        responseData.results &&
        responseData.results.length > 0
      "
    >
      <v-card class="mb-4 info-card">
        <v-card-title class="text-subtitle-1 pa-2 pa-sm-4">
          <div class="d-flex flex-wrap align-center">
            <!-- Model info - always present -->
            <div class="info-item mr-4 mb-1">
              <v-icon color="info" class="mr-1" size="small"> mdi-information </v-icon>
              <span class="model-name">
                <small class="text-caption text-medium-emphasis"
                  >{{ $t('resultsDisplay.modelLabel') }}:</small
                >
                {{ displayModelName(responseData.model_used_for_retrieval) }}
              </span>
            </div>

            <!-- Language info -->
            <div v-if="responseData.language_detected" class="info-item mr-4 mb-1">
              <v-icon color="info" class="mr-1" size="small"> mdi-translate </v-icon>
              <span>
                <small class="text-caption text-medium-emphasis"
                  >{{ $t('resultsDisplay.languageLabel') }}:</small
                >
                {{ responseData.language_detected }}
              </span>
            </div>

            <!-- Assertion status -->
            <div v-if="responseData.query_assertion_status" class="info-item mb-1">
              <v-icon :color="queryAssertionDisplay.color" class="mr-1" size="small">
                {{ queryAssertionDisplay.icon }}
              </v-icon>
              <span>
                <small class="text-caption text-medium-emphasis"
                  >{{ $t('resultsDisplay.assertionLabel') }}:</small
                >
                <v-chip
                  size="x-small"
                  :color="queryAssertionDisplay.color"
                  class="ml-1"
                  density="comfortable"
                >
                  {{ $t(queryAssertionDisplay.labelKey) }}
                </v-chip>
              </span>
            </div>
          </div>
        </v-card-title>
      </v-card>

      <v-list lines="two" class="rounded-lg mt-2">
        <ResultItem
          v-for="(result, index) in responseData.results"
          :key="`${result.hpo_id}-${index}`"
          :result="result"
          :rank="index + 1"
          :is-collected="collectedPhenotypeIds.has(result.hpo_id)"
          @add-to-collection="
            addToCollection($event, responseData.query_assertion_status || 'affirmed')
          "
        />
      </v-list>
    </div>

    <div
      v-else-if="
        resultType === 'textProcess' &&
        responseData &&
        responseData.aggregated_hpo_terms &&
        !hasValidTurnId
      "
    >
      <v-alert type="error" icon="mdi-alert-circle">
        {{ $t('resultsDisplay.defaultError') }}
      </v-alert>
    </div>

    <!-- No Results / Empty States -->
    <div
      v-else-if="
        resultType === 'query' &&
        responseData &&
        responseData.results &&
        responseData.results.length === 0
      "
    >
      <v-alert color="warning" icon="mdi-alert-circle">
        {{ $t('resultsDisplay.noTermsFound') }}
      </v-alert>
    </div>
    <div
      v-else-if="
        resultType === 'textProcess' &&
        responseData &&
        processedChunks.length === 0 &&
        extractionBackend !== 'llm'
      "
    >
      <v-alert color="warning" icon="mdi-alert-circle">
        {{ $t('resultsDisplay.textProcess.noChunksProcessed') }}
      </v-alert>
    </div>
    <div v-else-if="error">
      <v-alert type="error" icon="mdi-alert-circle">
        <template v-if="error.userMessageKey">
          {{ $t(error.userMessageKey, error.userMessageParams) }}
        </template>
        <template v-else>
          {{ error.detail || $t('resultsDisplay.defaultError') }}
        </template>
        <div v-if="showLoginNudge" class="mt-2">
          <v-btn
            variant="text"
            size="small"
            color="primary"
            prepend-icon="mdi-login"
            @click="openAuthDialog"
          >
            {{ $t('auth.nudge.loginForMore') }}
          </v-btn>
        </div>
      </v-alert>
    </div>
  </div>
</template>

<script>
import { logService } from '../services/logService';
import ResultItem from './ResultItem.vue';
import { useAuthStore } from '../stores/auth';
import { normalizeAssertionStatus } from '../composables/usePhenotypeCollection';

export default {
  name: 'ResultsDisplay',
  components: {
    ResultItem,
  },
  props: {
    responseData: {
      type: Object,
      default: null,
      validator: (value) => value === null || typeof value === 'object',
    },
    resultType: {
      type: String,
      default: 'query',
      validator: (value) => ['query', 'textProcess'].includes(value),
    },
    error: {
      type: Object,
      default: null,
    },
    collectedPhenotypes: {
      type: Array,
      default: () => [],
    },
    turnId: {
      type: String,
      default: '',
    },
  },
  emits: ['add-to-collection'],
  data() {
    return {
      modelNameCache: new Map(), // Cache for formatted model names (performance optimization)
    };
  },
  computed: {
    // Create a Set of collected phenotype IDs for O(1) lookup performance
    // This prevents reactive dependency issues when checking collection status in templates
    collectedPhenotypeIds() {
      return new Set(this.collectedPhenotypes.map((item) => item.hpo_id));
    },
    processedChunks() {
      return this.responseData?.processed_chunks ?? [];
    },
    extractionBackend() {
      return this.responseData?.meta?.extraction_backend ?? 'standard';
    },
    hasValidTurnId() {
      return typeof this.turnId === 'string' && this.turnId.length > 0;
    },
    showLoginNudge() {
      // Encourage anonymous users to sign in when they hit the LLM quota.
      return (
        this.error?.userMessageKey === 'errors.api.llmQuotaExceeded' &&
        !useAuthStore().isAuthenticated
      );
    },
    queryAssertionDisplay() {
      const status = normalizeAssertionStatus(this.responseData?.query_assertion_status);
      if (status === 'negated') {
        return { color: 'warning', icon: 'mdi-block-helper', labelKey: 'resultsDisplay.negated' };
      }
      if (status === 'uncertain') {
        return {
          color: 'blue-grey',
          icon: 'mdi-help-circle-outline',
          labelKey: 'resultsDisplay.uncertain',
        };
      }
      if (status === 'unknown') {
        return {
          color: 'grey',
          icon: 'mdi-help-circle-outline',
          labelKey: 'resultsDisplay.unknown',
        };
      }
      return { color: 'success', icon: 'mdi-check-circle', labelKey: 'resultsDisplay.affirmed' };
    },
  },
  methods: {
    openAuthDialog() {
      window.dispatchEvent(new CustomEvent('phentrieve:open-auth', { detail: { mode: 'login' } }));
    },
    addToCollection(phenotype, assertionStatus = 'affirmed') {
      const normalizedStatus = normalizeAssertionStatus(assertionStatus);
      // Convert text processing format to the expected format for collection
      const normalizedPhenotype = {
        hpo_id: phenotype.hpo_id,
        label: phenotype.name || phenotype.label, // API uses 'name' in text processing mode
        assertion_status: normalizedStatus,
        ...(Array.isArray(phenotype.modifiers) && phenotype.modifiers.length > 0
          ? { modifiers: phenotype.modifiers }
          : {}),
      };

      // Log the assertion status being used
      logService.debug('Setting assertion status for collection item', {
        hpoId: phenotype.hpo_id,
        originalStatus: assertionStatus,
        finalStatus: normalizedPhenotype.assertion_status,
      });

      logService.info('Adding phenotype to collection from results', {
        hpo_id: normalizedPhenotype.hpo_id,
        assertion_status: normalizedPhenotype.assertion_status,
        modifierCount: Array.isArray(normalizedPhenotype.modifiers)
          ? normalizedPhenotype.modifiers.length
          : 0,
      });

      this.$emit('add-to-collection', normalizedPhenotype);
    },
    displayModelName(name) {
      // Check cache first (performance optimization - prevents excessive re-computation)
      if (this.modelNameCache.has(name)) {
        return this.modelNameCache.get(name);
      }

      logService.debug('Formatting model name for display', { originalName: name });
      // Format model names to be more display-friendly on mobile
      if (!name) {
        logService.warn('Empty model name received');
        return '';
      }

      let formatted;
      // For typical model paths like org/model-name
      if (name.includes('/')) {
        const parts = name.split('/');
        formatted = parts[parts.length - 1]; // Return just the model name without organization
      }
      // Shorten long model names for mobile display
      else if (name.length > 25) {
        formatted = name.substring(0, 22) + '...';
      } else {
        formatted = name;
      }

      // Cache the result
      this.modelNameCache.set(name, formatted);
      return formatted;
    },
  },
};
</script>

<style scoped>
.results-container {
  margin-bottom: 16px;
}

.info-card .model-name {
  word-break: break-word;
}

.info-item {
  display: flex;
  align-items: flex-start;
}

/* On small screens */
@media (max-width: 600px) {
  /* Make card titles wrap better on mobile */
  :deep(.v-card-title) {
    display: block;
    font-size: 0.875rem;
    line-height: 1.4;
    padding: 8px 12px;
  }

  /* Improve layout for model info on mobile */
  .info-item {
    margin-bottom: 8px;
  }

  .info-item:last-child {
    margin-bottom: 0;
  }
}
</style>
