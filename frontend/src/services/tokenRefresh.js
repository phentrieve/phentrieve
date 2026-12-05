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

export const API_URL = import.meta.env.VITE_API_URL || '/api/v1';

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

let refreshPromise = null;

/** Perform a single refresh (bare axios so it bypasses apiClient interceptors). */
async function performRefresh() {
  const csrf = readCookie('csrf_token');
  const response = await axios.post(`${API_URL}/auth/refresh`, null, {
    withCredentials: true,
    headers: csrf ? { 'X-CSRF-Token': csrf } : {},
  });
  setAccessToken(response.data?.access_token || null);
  return response.data;
}

/**
 * Single-flight refresh helper shared by apiClient's 401 interceptor,
 * AuthService.refresh(), and PhentrieveService preflight token refresh.
 */
export function refreshAccessToken() {
  if (!refreshPromise) {
    refreshPromise = performRefresh().finally(() => {
      refreshPromise = null;
    });
  }
  return refreshPromise;
}
