<template>
  <div>
    <v-row dense>
      <v-col cols="12" md="6" class="pa-1">
        <v-select
          :model-value="options.llmMode"
          :items="[
            {
              title: $t('queryInterface.advancedOptions.llmModes.twoPhase'),
              value: 'two_phase',
            },
          ]"
          item-title="title"
          item-value="value"
          variant="outlined"
          density="compact"
          bg-color="surface"
          color="primary"
          hide-details
          @update:model-value="$emit('update', { llmMode: $event })"
        >
          <template #label>
            <span class="text-caption">{{ $t('queryInterface.advancedOptions.llmMode') }}</span>
          </template>
        </v-select>
      </v-col>
      <v-col cols="12" md="6" class="pa-1 d-flex align-center">
        <v-tooltip
          location="bottom"
          :text="$t('queryInterface.tooltips.extractModifiers')"
          :aria-label="$t('queryInterface.tooltips.extractModifiers')"
        >
          <template #activator="{ props }">
            <v-switch
              v-bind="props"
              :model-value="Boolean(options.extractModifiers)"
              :disabled="disabled"
              color="primary"
              inset
              density="compact"
              hide-details
              class="mt-0 pt-0"
              data-testid="extract-modifiers-switch"
              :aria-label="$t('queryInterface.accessibility.extractModifiersSwitch')"
              @update:model-value="$emit('update', { extractModifiers: Boolean($event) })"
            >
              <template #label>
                <span class="text-caption">{{
                  $t('queryInterface.advancedOptions.extractModifiers')
                }}</span>
              </template>
            </v-switch>
          </template>
        </v-tooltip>
      </v-col>
    </v-row>
    <v-alert type="warning" variant="tonal" density="compact" class="my-2">
      {{ $t('queryInterface.advancedOptions.llmDisclosure') }}
    </v-alert>
  </div>
</template>

<script setup>
// Options of the LLM extraction backend; the model is chosen next to the backend itself.
defineProps({
  options: { type: Object, required: true },
  disabled: { type: Boolean, default: false },
});

// Only the changed options
defineEmits(['update']);
</script>
