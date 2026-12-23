<template>
  <div class="full-text-note-curator">
    <FullTextWorkspace
      :summary="summary"
      :meta="meta"
      :expanded="expanded"
      :segments="curation.segments.value"
      :active-phenotype-id="activePhenotypeId"
      @toggle="$emit('toggle')"
      @hover="$emit('hover', $event)"
      @clear-hover="$emit('clear-hover')"
      @span-activate="onSpanActivate"
      @text-select="onTextSelect"
    />

    <AnnotationActionPopover
      :visible="popoverVisible"
      :target="popoverTarget"
      :mode="popoverMode"
      :can-revert="canRevert"
      :selected-text="activeSpanText"
      :annotations="activeAnnotations"
      :active-annotation-id="activeAnnotationId"
      @update:visible="onPopoverVisibility"
      @close="closePopover"
      @select-annotation="onSelectAnnotation"
      @change-term="onChangeTerm"
      @remove-annotation="onRemoveAnnotation"
      @add-to-collection="onAddToCollection"
      @annotate-selection="onAnnotateSelection"
      @revert="onRevert"
    />

    <HpoTermPickerDialog
      v-model="dialogOpen"
      :mode="dialogMode"
      :span-text="dialogSpanText"
      :candidates="dialogCandidates"
      :loading="dialogLoading"
      :error="dialogError"
      :assertion="dialogAssertion"
      @requery="runRequery"
      @submit="onDialogSubmit"
      @cancel="dialogOpen = false"
    />

    <v-snackbar
      v-model="snackbarOpen"
      data-testid="curation-undo-snackbar"
      timeout="6000"
      location="bottom"
    >
      {{ translate('annotatedDocumentPane.undo.removed', 'Annotation removed') }}
      <template #actions>
        <v-btn data-testid="curation-undo-action" variant="text" color="primary" @click="onUndo">
          {{ translate('annotatedDocumentPane.undo.action', 'Undo') }}
        </v-btn>
      </template>
    </v-snackbar>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import { useI18n } from 'vue-i18n';
import FullTextWorkspace from './query/FullTextWorkspace.vue';
import AnnotationActionPopover from './AnnotationActionPopover.vue';
import HpoTermPickerDialog from './HpoTermPickerDialog.vue';
import { useFullTextCuration } from '../composables/useFullTextCuration';
import { summarizeDocumentQuery, countDocumentWords } from '../composables/useUserNoteAnnotations';
import { normalizeFindingStatus } from '../utils/assertion';
import { logService } from '../services/logService';

const props = defineProps({
  item: { type: Object, required: true },
  noteText: { type: String, default: '' },
  expanded: { type: Boolean, default: false },
  activePhenotypeId: { type: String, default: null },
  queryOptions: { type: Object, default: () => ({}) },
});

const emit = defineEmits(['toggle', 'hover', 'clear-hover', 'add-to-collection']);

let i18n = null;
try {
  i18n = useI18n();
} catch {
  i18n = null;
}
function translate(key, fallback, params) {
  if (!i18n) return fallback;
  // A numeric `count` selects the plural form ("1 word | {count} words").
  return typeof params?.count === 'number'
    ? i18n.t(key, params, params.count)
    : i18n.t(key, params ?? {});
}

const curation = useFullTextCuration(props.item.id);

// Seed once the response is available (the component may mount during loading).
watch(
  () => props.item?.response,
  () => curation.ensureSeeded(props.item, props.noteText),
  { immediate: true }
);

watch(
  () => props.noteText,
  (next) => curation.setNoteText(next)
);

const summary = computed(() => summarizeDocumentQuery(props.noteText));
const meta = computed(() => {
  // The not-stored notice shown after a reload is not the note; do not count it.
  const words =
    props.noteText === translate('queryInterface.textNotStored', '')
      ? 0
      : countDocumentWords(props.noteText);
  return words
    ? translate('annotatedDocumentPane.wordCount', `${words} words`, { count: words })
    : '';
});

// Popover state
const popoverVisible = ref(false);
const popoverTarget = ref([0, 0]);
const popoverMode = ref('annotation'); // 'annotation' | 'selection'
const activeAnnotationIds = ref([]);
const activeAnnotationId = ref(null);
const activeSpanText = ref('');
const selectionSpan = ref(null);

const activeAnnotations = computed(() =>
  activeAnnotationIds.value.map((id) => curation.annotationById(id)).filter(Boolean)
);

const canRevert = computed(() =>
  activeAnnotationId.value ? curation.canRevert(activeAnnotationId.value) : false
);

function rectToTarget(rect) {
  if (!rect) return [0, 0];
  return [rect.left + rect.width / 2, rect.top];
}

function closePopover() {
  popoverVisible.value = false;
}

function onPopoverVisibility(next) {
  popoverVisible.value = next;
}

function onSelectAnnotation(id) {
  if (activeAnnotationIds.value.includes(id)) {
    activeAnnotationId.value = id;
  }
}

function onSpanActivate({ annotationIds, rect, text }) {
  const ids = Array.isArray(annotationIds) ? annotationIds : [];
  if (ids.length === 0) return;
  activeAnnotationIds.value = ids;
  activeAnnotationId.value = ids[0];
  activeSpanText.value = text || '';
  selectionSpan.value = null;
  popoverMode.value = 'annotation';
  popoverTarget.value = rectToTarget(rect);
  popoverVisible.value = true;
}

function onTextSelect({ text, start, end, rect }) {
  selectionSpan.value = { start, end, text };
  activeAnnotationIds.value = [];
  activeAnnotationId.value = null;
  activeSpanText.value = text || '';
  popoverMode.value = 'selection';
  popoverTarget.value = rectToTarget(rect);
  popoverVisible.value = true;
}

// Dialog state
const dialogOpen = ref(false);
const dialogMode = ref('replace'); // 'replace' | 'add'
const dialogSpanText = ref('');
const dialogCandidates = ref([]);
const dialogLoading = ref(false);
const dialogError = ref(false);
const dialogAssertion = ref('affirmed');

let requerySeq = 0;
let requeryController = null;

function cancelActiveRequery() {
  if (requeryController) {
    requeryController.abort();
    requeryController = null;
  }
}

watch(dialogOpen, (open) => {
  if (!open) {
    cancelActiveRequery();
  }
});

onBeforeUnmount(() => {
  cancelActiveRequery();
});

async function runRequery(text, { applyAssertion = false } = {}) {
  cancelActiveRequery();
  const seq = ++requerySeq;
  const controller = new AbortController();
  requeryController = controller;
  dialogLoading.value = true;
  dialogError.value = false;
  dialogCandidates.value = [];
  try {
    const { results, assertion } = await curation.requery(text, props.queryOptions, {
      signal: controller.signal,
    });
    if (seq !== requerySeq) return;
    dialogCandidates.value = results;
    if (applyAssertion && assertion) {
      dialogAssertion.value = normalizeFindingStatus(assertion);
    }
  } catch (error) {
    if (error?.type === 'CANCELED' || controller.signal.aborted || seq !== requerySeq) {
      return;
    }
    logService.error('Failed to re-query HPO term candidates', error);
    dialogCandidates.value = [];
    dialogError.value = true;
  } finally {
    if (seq === requerySeq) {
      dialogLoading.value = false;
    }
    if (requeryController === controller) {
      requeryController = null;
    }
  }
}

function openDialog(mode, spanText, initialAssertion = 'affirmed') {
  dialogMode.value = mode;
  // A marked span can cross a line break of the note.
  dialogSpanText.value = (spanText || '').replace(/\s+/g, ' ').trim();
  dialogAssertion.value = initialAssertion;
  dialogCandidates.value = [];
  dialogError.value = false;
  dialogOpen.value = true;
  if (dialogSpanText.value) {
    runRequery(dialogSpanText.value, { applyAssertion: mode === 'add' });
  }
}

function onChangeTerm() {
  closePopover();
  // Correcting the term must not turn an uncertain or unassessed finding into a present one.
  openDialog(
    'replace',
    activeSpanText.value,
    normalizeFindingStatus(curation.annotationById(activeAnnotationId.value)?.status)
  );
}

function onAnnotateSelection() {
  closePopover();
  openDialog('add', activeSpanText.value);
}

function onRemoveAnnotation() {
  closePopover();
  if (!activeAnnotationId.value) return;
  curation.remove(activeAnnotationId.value);
  snackbarOpen.value = true;
}

function onRevert() {
  closePopover();
  if (activeAnnotationId.value) curation.revert(activeAnnotationId.value);
}

function onAddToCollection() {
  closePopover();
  const ann = activeAnnotationId.value ? curation.annotationById(activeAnnotationId.value) : null;
  if (!ann) return;
  // The finding, not the clicked mark: the note may report the term both ways.
  const finding = curation.findings.value.find(({ hpo_id }) => hpo_id === ann.hpoId);
  emit('add-to-collection', {
    hpo_id: finding.hpo_id,
    label: finding.label,
    assertion_status: finding.status,
    ...(finding.temporality ? { temporality: finding.temporality } : {}),
    ...(finding.also_reported ? { also_reported: finding.also_reported } : {}),
    ...(finding.origin === 'manual' ? { assertion_set_by_user: true } : {}),
    ...(finding.modifiers ? { modifiers: finding.modifiers } : {}),
  });
}

function onDialogSubmit({ term, assertion }) {
  if (dialogMode.value === 'add') {
    if (selectionSpan.value) curation.addManual(selectionSpan.value, term, assertion);
  } else if (activeAnnotationId.value) {
    curation.replace(activeAnnotationId.value, term, assertion);
  }
  dialogOpen.value = false;
}

// Undo snackbar
const snackbarOpen = ref(false);
function onUndo() {
  curation.undo();
  snackbarOpen.value = false;
}
</script>

<style scoped>
.full-text-note-curator {
  display: contents;
}
</style>
