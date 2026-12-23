<template>
  <v-footer app class="d-flex justify-space-between pa-2" style="z-index: 1" role="contentinfo">
    <div class="d-flex align-center">
      <!-- Disclaimer Button (Legal - Left Side) -->
      <v-tooltip
        location="top"
        :text="$t('app.footer.disclaimerTooltip')"
        :aria-label="$t('app.footer.disclaimerTooltip')"
      >
        <template #activator="{ props }">
          <div class="d-flex align-center">
            <v-btn
              v-bind="props"
              icon
              variant="text"
              color="primary"
              size="small"
              class="mr-1"
              :aria-label="$t('app.footer.disclaimerTooltip')"
              @click="$emit('show-disclaimer')"
            >
              <v-icon>mdi-scale-balance</v-icon>
            </v-btn>
            <v-tooltip
              v-if="disclaimerStore.isCurrentVersionAcknowledged"
              location="top"
              :text="
                $t('app.footer.disclaimerAcknowledgedTooltip', {
                  date: disclaimerStore.formattedAcknowledgmentDate,
                })
              "
              :aria-label="
                $t('app.footer.disclaimerAcknowledgedTooltip', {
                  date: disclaimerStore.formattedAcknowledgmentDate,
                })
              "
            >
              <template #activator="{ props: acknowledgedProps }">
                <v-icon
                  v-bind="acknowledgedProps"
                  size="small"
                  color="success"
                  class="mr-2"
                  :aria-label="
                    $t('app.footer.disclaimerAcknowledgedTooltip', {
                      date: disclaimerStore.formattedAcknowledgmentDate,
                    })
                  "
                >
                  mdi-check-circle
                </v-icon>
              </template>
            </v-tooltip>
          </div>
        </template>
      </v-tooltip>
    </div>

    <div class="d-flex align-center">
      <LanguageSwitcher class="mr-2" />
      <!-- Conversation Settings Button -->
      <ConversationSettings class="mr-2" />
      <v-tooltip
        location="top"
        :text="$t('app.footer.tutorialTooltip')"
        :aria-label="$t('app.footer.tutorialTooltip')"
      >
        <template #activator="{ props }">
          <v-btn
            v-bind="props"
            icon
            variant="text"
            color="primary"
            size="small"
            class="mr-2"
            :aria-label="$t('app.footer.tutorialTooltip')"
            @click="$emit('start-tutorial')"
          >
            <v-icon>mdi-hand-pointing-up</v-icon>
          </v-btn>
        </template>
      </v-tooltip>
      <v-tooltip
        location="top"
        :text="$t('app.footer.faqTooltip')"
        :aria-label="$t('app.footer.faqTooltip')"
      >
        <template #activator="{ props }">
          <v-btn
            v-bind="props"
            icon
            variant="text"
            color="primary"
            size="small"
            class="mr-2"
            :to="{ name: 'faq' }"
            :aria-label="$t('app.footer.faqTooltip')"
          >
            <v-icon>mdi-help-circle-outline</v-icon>
          </v-btn>
        </template>
      </v-tooltip>
      <div class="d-none d-sm-flex align-center">
        <v-tooltip
          location="top"
          :text="$t('app.footer.logsTooltip')"
          :aria-label="$t('app.footer.logsTooltip')"
        >
          <template #activator="{ props }">
            <v-btn
              v-bind="props"
              icon
              variant="text"
              color="primary"
              size="small"
              class="mr-2"
              :aria-label="$t('app.footer.logsTooltip')"
              @click="logStore.toggleViewer"
            >
              <v-icon>mdi-text-box-search-outline</v-icon>
            </v-btn>
          </template>
        </v-tooltip>
        <template v-for="link in links" :key="link.icon">
          <!-- Developer integrations: live OpenAPI docs + AI agent (MCP) guide -->
          <v-divider v-if="link.startsGroup" vertical class="mx-1" />
          <v-tooltip location="top" :text="$t(link.label)" :aria-label="$t(link.label)">
            <template #activator="{ props }">
              <v-btn
                v-bind="{ ...props, ...link.target }"
                :icon="link.icon"
                size="small"
                variant="text"
                color="primary"
                :aria-label="$t(link.label)"
                class="mr-1"
              />
            </template>
          </v-tooltip>
        </template>
      </div>
      <!-- Phones: secondary links collapse into one menu so the footer never overflows -->
      <v-menu location="top end">
        <template #activator="{ props }">
          <v-btn
            v-bind="props"
            class="d-sm-none mr-1"
            icon="mdi-dots-horizontal"
            variant="text"
            color="primary"
            size="small"
            :aria-label="$t('app.footer.more')"
          />
        </template>
        <v-list density="compact">
          <v-list-item
            prepend-icon="mdi-text-box-search-outline"
            :title="$t('app.footer.logsTooltip')"
            @click="logStore.toggleViewer"
          />
          <v-list-item
            v-for="link in links"
            :key="link.icon"
            :prepend-icon="link.icon"
            :title="$t(link.label)"
            v-bind="link.target"
          />
        </v-list>
      </v-menu>
      <v-tooltip
        location="top"
        :text="$t('app.footer.versionTooltip')"
        :aria-label="$t('app.footer.versionTooltip')"
      >
        <template #activator="{ props }">
          <v-btn
            v-bind="props"
            icon
            variant="text"
            size="small"
            :color="connected ? 'primary' : 'error'"
            :aria-label="$t('app.footer.versionTooltip')"
            @click="$emit('show-version')"
          >
            <v-badge :color="connected ? 'success' : 'error'" dot offset-x="-2" offset-y="-2">
              <v-icon>mdi-information-outline</v-icon>
            </v-badge>
          </v-btn>
        </template>
      </v-tooltip>
    </div>
  </v-footer>
</template>

<script setup>
import ConversationSettings from './ConversationSettings.vue';
import LanguageSwitcher from './LanguageSwitcher.vue';
import { GITHUB_REPO_URL } from '../constants/urls';
import { useApiHealth } from '../services/api-health';
import { API_URL } from '../services/apiClient';
import { useDisclaimerStore } from '../stores/disclaimer';
import { useLogStore } from '../stores/log';

defineEmits(['show-disclaimer', 'start-tutorial', 'show-version']);

const disclaimerStore = useDisclaimerStore();
const logStore = useLogStore();
const { connected } = useApiHealth();

const external = (href) => ({ href, target: '_blank', rel: 'noopener noreferrer' });

// Icon buttons on wide screens, menu entries on phones
const links = [
  {
    icon: 'mdi-github',
    label: 'app.footer.githubTooltip',
    target: external(GITHUB_REPO_URL),
  },
  {
    icon: 'mdi-book-open-page-variant-outline',
    label: 'app.footer.docsTooltip',
    target: external('https://phentrieve.github.io/phentrieve/'),
  },
  {
    icon: 'mdi-license',
    label: 'app.footer.licenseTooltip',
    target: external(`${GITHUB_REPO_URL}/blob/main/LICENSE`),
  },
  {
    icon: 'mdi-api',
    label: 'app.footer.apiTooltip',
    // Derived from the API base: relative in deployed setups, absolute in local development
    target: external(`${API_URL}/docs`),
    startsGroup: true,
  },
  {
    icon: 'mdi-robot-outline',
    label: 'app.footer.mcpTooltip',
    target: { to: { name: 'connect' } },
  },
];
</script>
