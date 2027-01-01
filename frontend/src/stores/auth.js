/**
 * Pinia store for authentication state.
 *
 * The access token lives in memory only (see services/authToken); only the
 * lightweight user object is persisted so the UI can render the signed-in
 * state immediately on reload, after which a silent refresh restores the
 * token. Mirrors the setup-store + persistedstate pattern used by the
 * disclaimer store.
 *
 * @module stores/auth
 */

import { defineStore } from 'pinia';
import { ref, computed } from 'vue';

import AuthService from '../services/AuthService';
import apiClient, { readCookie } from '../services/apiClient';
import { setAccessToken, clearAccessToken } from '../services/authToken';
import { onRefreshUnauthorized, invalidateRefresh } from '../services/tokenRefresh';
import { logService } from '../services/logService';
import { useConversationStore } from './conversation';
import { useDiseaseRankingStore } from './diseaseRanking';
import { useFullTextCurationStore } from './fullTextCuration';
import { useLogStore } from './log';

// Waits before the session is restored again after a failure that says nothing about it
const RESTORE_RETRY_MS = [2000, 5000, 15000, 30000, 60000];
// Shorter than PHENTRIEVE_AUTH_REFRESH_REUSE_GRACE_SECONDS: the server answers 409 for a
// token it already rotated, and after the grace period takes its reuse for theft.
const MAX_RETRY_AFTER_CONFLICT_MS = 15000;

const ownerOf = (user) => user?.email?.trim().toLowerCase() || '';

const DATA_OWNER_KEY = 'phentrieve-data-owner';

export const useAuthStore = defineStore(
  'auth',
  () => {
    // ===========================
    // State
    // ===========================
    const user = ref(null); // { email, is_verified } | null (persisted)
    const quota = ref(null); // { quota_limit, quota_remaining, ... } | null
    const initialized = ref(false);

    // ===========================
    // Getters
    // ===========================
    const isAuthenticated = computed(() => user.value !== null);
    const isVerified = computed(() => user.value?.is_verified === true);
    const email = computed(() => user.value?.email || null);

    // ===========================
    // Internal helpers
    // ===========================
    let sessionGeneration = 0;

    // Whose notes and phenotypes this browser holds: '' for nobody's, null if never stored. It
    // outlives an expired session, so that signing in as somebody else can be told from
    // signing in again. All tabs share the data, so the storage decides: what this tab
    // remembers may be older than the last sign-in elsewhere, and only serves if it is missing.
    let rememberedOwner = null;

    function readDataOwner() {
      try {
        return localStorage.getItem(DATA_OWNER_KEY) ?? rememberedOwner;
      } catch {
        return rememberedOwner;
      }
    }

    function writeDataOwner(owner) {
      rememberedOwner = owner;
      try {
        // If the storage is full, no owner is better than the previous one
        localStorage.removeItem(DATA_OWNER_KEY);
        localStorage.setItem(DATA_OWNER_KEY, owner);
      } catch (error) {
        logService.warn('Could not store the owner of the local data', {
          message: error?.message,
        });
      }
    }

    function setSession(accessToken, userPayload) {
      sessionGeneration += 1;
      setAccessToken(accessToken);
      const next = ownerOf(userPayload);
      if (next) {
        const previous = readDataOwner() ?? ownerOf(user.value);
        // Data entered before signing in belongs to nobody yet and is kept
        if (previous && previous !== next) wipeLocalData();
        writeDataOwner(next);
      }
      user.value = userPayload || null;
    }

    /**
     * Remove notes, annotations, phenotypes, rankings and logs, from memory and storage, so
     * that the next user of a shared workstation never sees them.
     */
    function wipeLocalData() {
      const conversation = useConversationStore();
      conversation.resetAll();
      useLogStore().clearLogs();
      // Without waiting for the next batched write ($persist is missing without the plugin)
      conversation.$persist?.();
      useFullTextCurationStore().$persist?.();
    }

    function clearSession() {
      sessionGeneration += 1;
      writeDataOwner(readDataOwner() ?? ownerOf(user.value));
      invalidateRefresh();
      clearAccessToken();
      user.value = null;
      quota.value = null;
    }

    onRefreshUnauthorized(clearSession);

    // Signed out or changed user in another tab, which has wiped the shared data. What only this
    // tab holds (a draft, patient metadata, a running request, logs) goes too. The shared data
    // is left alone: a tab that was frozen may find that of the next user there by now.
    window.addEventListener('storage', ({ key, newValue }) => {
      if (key !== DATA_OWNER_KEY || newValue === null) return;
      const previous = rememberedOwner;
      rememberedOwner = newValue;
      if (!previous || previous === newValue) return;
      useConversationStore().sessionResetCount += 1;
      useDiseaseRankingStore().clearCase();
      useLogStore().clearLogs();
    });

    // ===========================
    // Actions
    // ===========================
    async function register(emailValue, password) {
      return AuthService.register(emailValue, password);
    }

    async function verify(token) {
      return AuthService.verify(token);
    }

    async function resendVerification(emailValue) {
      return AuthService.resendVerification(emailValue);
    }

    async function login(emailValue, password) {
      const data = await AuthService.login(emailValue, password);
      invalidateRefresh({ clearCsrf: false });
      setSession(data.access_token, data.user);
      return data.user;
    }

    async function logout() {
      // Bump refresh generation immediately so any in-flight refresh cannot
      // restore the token while /auth/logout is in progress; keep csrf_token
      // until AuthService.logout() sends it, then clearSession() expires it.
      invalidateRefresh({ clearCsrf: false });
      const owner = readDataOwner();
      // Before the request, which may take long or never finish
      wipeLocalData();
      try {
        await AuthService.logout();
      } catch (error) {
        logService.debug('Logout request failed (clearing locally anyway)', {
          message: error?.message,
        });
      }
      // Again for what was entered meanwhile, unless somebody else has signed in elsewhere
      if (readDataOwner() === owner) {
        wipeLocalData();
        writeDataOwner('');
      }
      clearSession();
    }

    async function fetchMe() {
      const me = await AuthService.me();
      user.value = me;
      return me;
    }

    /**
     * Silent session restore on app start: try to refresh using the HttpOnly
     * cookie. If the server rejects it (401/403), clear any stale persisted user. An
     * unreachable server or a 5xx says nothing about the session: keep it and try again
     * later. Never throws.
     *
     * The refresh exchanges the HttpOnly refresh cookie for a fresh access
     * token, but it also requires the readable `csrf_token` cookie (double-submit
     * CSRF) that the server sets alongside it. When that cookie is absent there
     * is no session to restore, so we skip the network call entirely — this
     * avoids a guaranteed 403 (and its console noise) on every anonymous visit.
     * Any stale persisted user is cleared in that case.
     */
    async function initialize() {
      if (initialized.value) return;
      if (!readCookie('csrf_token')) {
        if (user.value) clearSession();
        initialized.value = true;
        return;
      }
      await restoreSession(RESTORE_RETRY_MS);
      initialized.value = true;
    }

    async function restoreSession([delay, ...laterDelays]) {
      const gen = sessionGeneration;
      try {
        const data = await AuthService.refresh();
        if (gen === sessionGeneration) {
          setSession(data.access_token, data.user);
        }
      } catch (error) {
        if (gen !== sessionGeneration) return;
        if ([401, 403].includes(error?.response?.status)) {
          clearSession();
        } else if (
          delay &&
          !(error?.response?.status === 409 && delay > MAX_RETRY_AFTER_CONFLICT_MS)
        ) {
          setTimeout(() => {
            if (gen === sessionGeneration) restoreSession(laterDelays);
          }, delay);
        }
      }
    }

    async function requestPasswordReset(emailValue) {
      return AuthService.requestPasswordReset(emailValue);
    }

    async function confirmPasswordReset(token, newPassword) {
      return AuthService.confirmPasswordReset(token, newPassword);
    }

    async function fetchQuota() {
      try {
        const { data } = await apiClient.get('/text/quota');
        quota.value = data;
        return data;
      } catch (error) {
        logService.debug('Quota fetch failed', { message: error?.message });
        return null;
      }
    }

    return {
      // state
      user,
      quota,
      initialized,
      // getters
      isAuthenticated,
      isVerified,
      email,
      // actions
      setSession,
      clearSession,
      register,
      verify,
      resendVerification,
      login,
      logout,
      fetchMe,
      initialize,
      requestPasswordReset,
      confirmPasswordReset,
      fetchQuota,
    };
  },
  {
    persist: {
      key: 'phentrieve-auth',
      storage: localStorage,
      pick: ['user'],
    },
  }
);
