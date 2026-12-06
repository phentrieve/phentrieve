/**
 * Shared single-flight JWT refresh and cookie helpers.
 *
 * Kept separate from `apiClient.js` so callers like `PhentrieveService` can
 * statically import `refreshAccessToken` without pulling in `axios.create(...)`
 * side effects or triggering ineffective dynamic-import chunk warnings.
 *
 * @module services/tokenRefresh
 */

import axios from 'axios';
import { setAccessToken } from './authToken';

export const API_URL = (import.meta.env.VITE_API_URL || '/api/v1').replace(/\/+$/, '');

/** Read a non-HttpOnly cookie (used for the double-submit CSRF token). */
export function readCookie(name) {
  if (typeof document === 'undefined' || !document.cookie) return null;
  const target = `${name}=`;
  for (const part of document.cookie.split(';')) {
    const trimmed = part.trim();
    if (trimmed.startsWith(target)) {
      return decodeURIComponent(trimmed.slice(target.length));
    }
  }
  return null;
}

const REFRESH_TIMEOUT_MS = 15000;

let refreshPromise = null;
let refreshGeneration = 0;
let unauthorizedCallback = null;

function clearCsrfCookie() {
  if (typeof document === 'undefined') return;
  const secure =
    typeof location !== 'undefined' && location.protocol === 'https:' ? '; Secure' : '';
  document.cookie = `csrf_token=; Path=/; Expires=Thu, 01 Jan 1970 00:00:00 GMT; SameSite=Lax${secure}`;
}

/**
 * Invalidate any in-flight refresh so it cannot repopulate the access token
 * after logout or session clear, and expire the readable CSRF cookie.
 */
export function invalidateRefresh({ clearCsrf = true } = {}) {
  refreshGeneration += 1;
  refreshPromise = null;
  if (clearCsrf) {
    clearCsrfCookie();
  }
}

/** Register a callback invoked when `/auth/refresh` fails with 401 or 403. */
export function onRefreshUnauthorized(cb) {
  unauthorizedCallback = typeof cb === 'function' ? cb : null;
}

/** Perform a single refresh (bare axios so it bypasses apiClient interceptors). */
async function performRefresh() {
  const gen = refreshGeneration;
  const csrf = readCookie('csrf_token');
  try {
    const response = await axios.post(`${API_URL}/auth/refresh`, null, {
      withCredentials: true,
      timeout: REFRESH_TIMEOUT_MS,
      headers: csrf ? { 'X-CSRF-Token': csrf } : {},
    });
    if (gen !== refreshGeneration) {
      throw new Error('Refresh invalidated');
    }
    setAccessToken(response.data?.access_token || null);
    return response.data;
  } catch (error) {
    const status = error?.response?.status;
    if ((status === 401 || status === 403) && gen === refreshGeneration) {
      clearCsrfCookie();
      unauthorizedCallback?.();
    }
    throw error;
  }
}

/**
 * Single-flight refresh helper shared by apiClient's 401 interceptor,
 * AuthService.refresh(), and PhentrieveService preflight token refresh.
 */
export function refreshAccessToken() {
  if (!refreshPromise) {
    const p = performRefresh().finally(() => {
      if (refreshPromise === p) {
        refreshPromise = null;
      }
    });
    refreshPromise = p;
  }
  return refreshPromise;
}
