<template>
  <div>
    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <v-select
          :model-value="options.chunkingStrategy"
          :items="[
            'simple',
            'semantic',
            'detailed',
            'sliding_window',
            'sliding_window_cleaned',
            'sliding_window_punct_cleaned',
            'sliding_window_punct_conj_cleaned',
          ]"
          variant="outlined"
          density="compact"
          bg-color="surface"
          color="primary"
          hide-details
          @update:model-value="$emit('update', 'chunkingStrategy', $event)"
        >
          <template #label>
            <span class="text-caption">{{
              $t('queryInterface.advancedOptions.chunkingStrategy')
            }}</span>
          </template>
        </v-select>
      </v-col>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.windowSize"
          :label="$t('queryInterface.advancedOptions.windowSize')"
          :min="1"
          @update:model-value="$emit('update', 'windowSize', $event)"
        />
      </v-col>
    </v-row>

    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.stepSize"
          :label="$t('queryInterface.advancedOptions.stepSize')"
          :min="1"
          @update:model-value="$emit('update', 'stepSize', $event)"
        />
      </v-col>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.chunkRetrievalThreshold"
          :label="$t('queryInterface.advancedOptions.chunkThreshold')"
          :step="0.01"
          :min="0"
          :max="1"
          @update:model-value="$emit('update', 'chunkRetrievalThreshold', $event)"
        />
      </v-col>
    </v-row>

    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.aggregatedTermConfidence"
          :label="$t('queryInterface.advancedOptions.aggConfidence')"
          :step="0.01"
          :min="0"
          :max="1"
          @update:model-value="$emit('update', 'aggregatedTermConfidence', $event)"
        />
      </v-col>
      <v-col cols="12" md="6" class="pa-1 d-flex align-center">
        <v-switch
          :model-value="options.noAssertionDetectionForTextProcess"
          color="primary"
          hide-details
          density="compact"
          inset
          :true-value="false"
          :false-value="true"
          @update:model-value="$emit('update', 'noAssertionDetectionForTextProcess', $event)"
        >
          <template #label>
            <span class="text-caption">{{
              $t('queryInterface.advancedOptions.detectAssertions')
            }}</span>
          </template>
        </v-switch>
      </v-col>
    </v-row>

    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.splitThreshold"
          :label="$t('queryInterface.advancedOptions.splitThreshold')"
          :step="0.01"
          :min="0"
          :max="1"
          @update:model-value="$emit('update', 'splitThreshold', $event)"
        />
      </v-col>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.minSegmentLength"
          :label="$t('queryInterface.advancedOptions.minSegmentLength')"
          :min="1"
          @update:model-value="$emit('update', 'minSegmentLength', $event)"
        />
      </v-col>
    </v-row>

    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <NumberField
          :model-value="options.numResultsPerChunk"
          :label="$t('queryInterface.advancedOptions.numResultsPerChunk')"
          :min="1"
          @update:model-value="$emit('update', 'numResultsPerChunk', $event)"
        />
      </v-col>
      <v-col cols="12" md="6" class="pa-1 d-flex align-center">
        <v-switch
          :model-value="options.topTermPerChunkForAggregation"
          color="primary"
          hide-details
          density="compact"
          inset
          @update:model-value="$emit('update', 'topTermPerChunkForAggregation', $event)"
        >
          <template #label>
            <span class="text-caption">{{
              $t('queryInterface.advancedOptions.topTermPerChunk')
            }}</span>
          </template>
        </v-switch>
      </v-col>
    </v-row>
  </div>
</template>

<script setup>
import NumberField from './NumberField.vue';

// Options of the standard (retrieval) extraction backend.
defineProps({
  options: { type: Object, required: true },
});

// (name of the option, new value)
defineEmits(['update']);
</script>
