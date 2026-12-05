/**
 * In-memory holder for the short-lived access token.
 *
 * The access token is deliberately NOT persisted (XSS-safe): it lives only in
 * this module for the lifetime of the page and is restored via a silent
 * `/auth/refresh` on app start. The auth store is the single writer; the API
 * client and PhentrieveService are readers.
 *
 * @module services/authToken
 */

let accessToken = null;

/** @returns {string|null} the current access token, or null if signed out */
export function getAccessToken() {
  return accessToken;
}

/** @param {string|null} token */
export function setAccessToken(token) {
  accessToken = token || null;
}

export function clearAccessToken() {
  accessToken = null;
}

/**
 * Return true if the JWT access token is expired or within ``leewaySeconds`` of
 * expiry. Returns false for non-JWT / malformed tokens so unit-test dummy
 * tokens are left untouched.
 */
export function isAccessTokenExpiringSoon(token = accessToken, leewaySeconds = 30) {
  if (!token || typeof token !== 'string') return false;
  const parts = token.split('.');
  if (parts.length !== 3) return false;
  try {
    const base64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const padded = base64.padEnd(Math.ceil(base64.length / 4) * 4, '=');
    const payload = JSON.parse(atob(padded));
    if (typeof payload?.exp !== 'number') return false;
    return payload.exp <= Math.floor(Date.now() / 1000) + leewaySeconds;
  } catch {
    return false;
  }
}
