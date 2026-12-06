import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import axios from 'axios';

import apiClient, { readCookie } from '../../services/apiClient';
import { setAccessToken, clearAccessToken } from '../../services/authToken';

describe('apiClient', () => {
  beforeEach(() => {
    clearAccessToken();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('readCookie extracts a named cookie value', () => {
    document.cookie = 'csrf_token=abc123';
    expect(readCookie('csrf_token')).toBe('abc123');
    expect(readCookie('nonexistent_cookie')).toBe(null);
  });

  it('request interceptor attaches the bearer token when set', () => {
    setAccessToken('tok-123');
    const handler = apiClient.interceptors.request.handlers[0].fulfilled;
    const config = handler({ headers: {} });
    expect(config.headers.Authorization).toBe('Bearer tok-123');
  });

  it('request interceptor omits the auth header when signed out', () => {
    clearAccessToken();
    const handler = apiClient.interceptors.request.handlers[0].fulfilled;
    const config = handler({ headers: {} });
    expect(config.headers.Authorization).toBeUndefined();
  });

  it.each([
    '/auth/login',
    '/auth/register',
    '/auth/refresh',
    '/auth/verify',
    '/auth/resend-verification',
    '/auth/password-reset/request',
    '/auth/password-reset/confirm',
  ])('does not attempt refresh or replay on 401 from %s', async (url) => {
    const refreshSpy = vi.spyOn(axios, 'post').mockResolvedValue({
      data: { access_token: 'new-tok' },
    });
    const rejectedHandler = apiClient.interceptors.response.handlers[0].rejected;
    const error = {
      response: { status: 401 },
      config: { url, headers: {} },
    };

    await expect(rejectedHandler(error)).rejects.toBe(error);
    expect(refreshSpy).not.toHaveBeenCalled();
  });

  it('attempts refresh on 401 from /auth/me', async () => {
    const refreshSpy = vi.spyOn(axios, 'post').mockRejectedValueOnce({
      response: { status: 401 },
    });
    const rejectedHandler = apiClient.interceptors.response.handlers[0].rejected;
    const error = {
      response: { status: 401 },
      config: { url: '/auth/me', headers: {} },
    };

    await expect(rejectedHandler(error)).rejects.toBe(error);
    expect(refreshSpy).toHaveBeenCalledTimes(1);
    expect(refreshSpy.mock.calls[0][0]).toContain('/auth/refresh');
  });
});
