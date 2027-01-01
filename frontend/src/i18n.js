import { watch } from 'vue';
import { createI18n } from 'vue-i18n';

// Bundle English eagerly as default/fallback; lazy-load other locales on demand.
import en from './locales/en.json';

const LOCALE_LOADERS = {
  de: () => import('./locales/de.json'),
  fr: () => import('./locales/fr.json'),
  es: () => import('./locales/es.json'),
  nl: () => import('./locales/nl.json'),
};
const supportedLocales = new Set(['en', ...Object.keys(LOCALE_LOADERS)]);

// Determine initial locale: localStorage > browser language > default ('en')
export let initialLocale = 'en'; // Default
try {
  const savedLang = localStorage.getItem('phentrieve-lang');
  if (savedLang && supportedLocales.has(savedLang)) {
    initialLocale = savedLang;
  } else {
    const browserLang = navigator.language.split('-')[0];
    if (supportedLocales.has(browserLang)) {
      initialLocale = browserLang;
    }
  }
} catch {
  console.warn('Could not access localStorage for language preference. Defaulting to English.');
}

const i18n = createI18n({
  legacy: false, // Use Composition API features by default
  locale: 'en',
  fallbackLocale: 'en',
  messages: { en },

  // Critical: Ensure $t is available in Options API components
  globalInjection: true,

  // Use runtime-only mode to avoid eval() usage for better CSP compatibility
  runtimeOnly: true,
  // Pre-compile all messages to avoid dynamic compilation
  compileMode: 'hoist',

  // Other configuration options
  warnHtmlMessage: false, // Allow HTML in messages (e.g., for FAQ)
  missingWarn: import.meta.env.MODE !== 'production', // Show missing warnings only in dev
  fallbackWarn: import.meta.env.MODE !== 'production', // Show fallback warnings only in dev
  // No escapeParameter: Vue escapes text already, and escaping twice shows "suture&#x2F;fontanelle".
  // Messages rendered with v-html must therefore not take parameters.
});

export async function loadLocale(code) {
  const target = supportedLocales.has(code) ? code : 'en';
  if (target !== 'en' && !i18n.global.availableLocales.includes(target)) {
    // eslint-disable-next-line security/detect-object-injection
    const mod = await LOCALE_LOADERS[target]();
    i18n.global.setLocaleMessage(target, mod.default ?? mod);
  }
  i18n.global.locale.value = target;
  return target;
}

// Keep <html lang> in sync so screen readers and hyphenation use the active language
watch(
  i18n.global.locale,
  (locale) => {
    document.documentElement.lang = locale;
  },
  { immediate: true }
);

export default i18n;
