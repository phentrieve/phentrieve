/**
 * Shared axios instance for authenticated API access.
 *
 * - Attaches the bearer access token to every request.
 * - Sends cookies (refresh + CSRF) via `withCredentials`.
 * - On a 401, performs a single-flight `/auth/refresh` and retries the original
 *   request once. Concurrent 401s share the same refresh promise.
 *
 * @module services/apiClient
 */

import axios from 'axios';
import { getAccessToken, clearAccessToken } from './authToken';
import { API_URL, readCookie, refreshAccessToken } from './tokenRefresh';

export { API_URL, readCookie, refreshAccessToken };

const apiClient = axios.create({ baseURL: API_URL, withCredentials: true });

apiClient.interceptors.request.use((config) => {
  const token = getAccessToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const original = error.config;
    const status = error.response?.status;
    const isNonRefreshableAuthCall = /\/auth\/(?!me(?:$|\?))/.test(original?.url || '');
    if (status === 401 && original && !original._retried && !isNonRefreshableAuthCall) {
      original._retried = true;
      try {
        await refreshAccessToken();
        return apiClient(original);
      } catch {
        clearAccessToken();
      }
    }
    return Promise.reject(error);
  }
);

export default apiClient;
