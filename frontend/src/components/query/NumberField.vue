<template>
  <v-text-field
    v-model="draft"
    type="number"
    :min="min"
    :max="max"
    :step="step"
    variant="outlined"
    density="compact"
    bg-color="surface"
    color="primary"
    hide-details
    @update:model-value="onInput"
    @blur="draft = modelValue"
  >
    <template #label>
      <span class="text-caption">{{ label }}</span>
    </template>
  </v-text-field>
</template>

<script setup>
import { ref, watch } from 'vue';

const props = defineProps({
  modelValue: { type: Number, required: true },
  label: { type: String, required: true },
  min: { type: Number, default: 0 },
  max: { type: Number, default: undefined },
  // 1 allows whole numbers only
  step: { type: Number, default: 1 },
});

const emit = defineEmits(['update:modelValue']);

// What is in the field, which can be empty or out of range while it is being edited. Only
// usable numbers are emitted; leaving the field shows the value in effect again.
const draft = ref(props.modelValue);

watch(
  () => props.modelValue,
  (value) => {
    if (Number(draft.value) !== value) draft.value = value;
  }
);

function onInput(text) {
  const value = Number(text);
  const usable =
    text !== '' &&
    text != null &&
    value >= props.min &&
    (props.max === undefined || value <= props.max) &&
    (props.step !== 1 || Number.isInteger(value));
  if (usable) emit('update:modelValue', value);
}
</script>
