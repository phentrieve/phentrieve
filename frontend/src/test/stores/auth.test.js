import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { createPinia, setActivePinia } from 'pinia';
import axios from 'axios';

vi.mock('../../services/AuthService', () => ({
  default: {
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refresh: vi.fn(),
    me: vi.fn(),
    verify: vi.fn(),
    resendVerification: vi.fn(),
    requestPasswordReset: vi.fn(),
    confirmPasswordReset: vi.fn(),
  },
}));
vi.mock('../../services/apiClient', () => ({ default: { get: vi.fn() }, readCookie: vi.fn() }));

import AuthService from '../../services/AuthService';
import { readCookie } from '../../services/apiClient';
import { useAuthStore } from '../../stores/auth';
import { useLogStore } from '../../stores/log';
import { getAccessToken } from '../../services/authToken';
import {
  invalidateRefresh,
  refreshAccessToken,
  readCookie as readRealCookie,
} from '../../services/tokenRefresh';

describe('auth store', () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    document.cookie = 'csrf_token=; Path=/; Expires=Thu, 01 Jan 1970 00:00:00 GMT';
  });

  it('starts unauthenticated', () => {
    const store = useAuthStore();
    expect(store.isAuthenticated).toBe(false);
    expect(store.isVerified).toBe(false);
    expect(store.email).toBe(null);
  });

  it('login stores the in-memory token and user', async () => {
    AuthService.login.mockResolvedValue({
      access_token: 'abc',
      user: { email: 'a@ex.com', is_verified: true },
    });
    const store = useAuthStore();
    await store.login('a@ex.com', 'pw');
    expect(store.isAuthenticated).toBe(true);
    expect(store.isVerified).toBe(true);
    expect(store.email).toBe('a@ex.com');
    expect(getAccessToken()).toBe('abc');
  });

  it('logout clears the session even when the request fails', async () => {
    AuthService.login.mockResolvedValue({
      access_token: 'abc',
      user: { email: 'a@ex.com', is_verified: false },
    });
    AuthService.logout.mockRejectedValue(new Error('network'));
    const store = useAuthStore();
    await store.login('a@ex.com', 'pw');
    await store.logout();
    expect(store.isAuthenticated).toBe(false);
    expect(getAccessToken()).toBe(null);
  });

  it('initialize restores a session via refresh when the csrf cookie is present', async () => {
    readCookie.mockReturnValue('csrf-1');
    AuthService.refresh.mockResolvedValue({
      access_token: 'r1',
      user: { email: 'b@ex.com', is_verified: true },
    });
    const store = useAuthStore();
    await store.initialize();
    expect(AuthService.refresh).toHaveBeenCalledTimes(1);
    expect(store.isAuthenticated).toBe(true);
    expect(getAccessToken()).toBe('r1');
  });

  it('initialize clears a stale persisted user when refresh fails', async () => {
    readCookie.mockReturnValue('csrf-1');
    AuthService.refresh.mockRejectedValue(new Error('401'));
    const store = useAuthStore();
    store.user = { email: 'stale@ex.com', is_verified: false };
    await store.initialize();
    expect(store.isAuthenticated).toBe(false);
    expect(getAccessToken()).toBe(null);
  });

  it('initialize skips refresh entirely when no session cookie exists', async () => {
    // Anonymous visit: no csrf_token cookie -> no session to restore, so the
    // refresh request (which would 403) must not be made at all.
    readCookie.mockReturnValue(null);
    const store = useAuthStore();
    await store.initialize();
    expect(AuthService.refresh).not.toHaveBeenCalled();
    expect(store.isAuthenticated).toBe(false);
    expect(getAccessToken()).toBe(null);
  });

  it('initialize clears a stale persisted user without a network call when the cookie is gone', async () => {
    readCookie.mockReturnValue(null);
    const store = useAuthStore();
    store.user = { email: 'stale@ex.com', is_verified: false };
    await store.initialize();
    expect(AuthService.refresh).not.toHaveBeenCalled();
    expect(store.isAuthenticated).toBe(false);
  });

  it('logout clears in-memory application logs on shared workstations', async () => {
    AuthService.logout.mockResolvedValue({ message: 'Signed out.' });
    const logStore = useLogStore();
    logStore.addLogEntry({ message: 'Clinical session event', level: 'INFO' });
    expect(logStore.logs).toHaveLength(1);

    const store = useAuthStore();
    await store.logout();

    expect(logStore.logs).toEqual([]);
  });

  it('prevents an in-flight refresh from restoring the access token after logout', async () => {
    let resolveRefresh;
    vi.spyOn(axios, 'post').mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveRefresh = resolve;
        })
    );
    AuthService.logout.mockResolvedValue({ message: 'Signed out.' });
    document.cookie = 'csrf_token=csrf-live; Path=/';

    const store = useAuthStore();
    store.setSession('old-tok', { email: 'a@ex.com', is_verified: true });

    const refreshPromise = refreshAccessToken();
    await store.logout();

    resolveRefresh({ data: { access_token: 'late-tok' } });
    await expect(refreshPromise).rejects.toThrow();

    expect(getAccessToken()).toBe(null);
    expect(readRealCookie('csrf_token')).toBe(null);
  });

  it('expires stale csrf_token cookie when refresh returns 401 or 403', async () => {
    document.cookie = 'csrf_token=stale-csrf; Path=/';
    vi.spyOn(axios, 'post').mockRejectedValueOnce({
      response: { status: 401 },
    });

    await expect(refreshAccessToken()).rejects.toBeTruthy();
    expect(readRealCookie('csrf_token')).toBe(null);

    document.cookie = 'csrf_token=stale-csrf-2; Path=/';
    vi.spyOn(axios, 'post').mockRejectedValueOnce({
      response: { status: 403 },
    });

    await expect(refreshAccessToken()).rejects.toBeTruthy();
    expect(readRealCookie('csrf_token')).toBe(null);
  });

  it('does not wipe a new session csrf_token when an invalidated refresh rejects with 401', async () => {
    let rejectRefresh;
    vi.spyOn(axios, 'post').mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectRefresh = reject;
        })
    );
    document.cookie = 'csrf_token=old-csrf; Path=/';

    const refreshPromise = refreshAccessToken();
    invalidateRefresh();
    document.cookie = 'csrf_token=new-session-csrf; Path=/';

    rejectRefresh({ response: { status: 401 } });
    await expect(refreshPromise).rejects.toBeTruthy();

    expect(readRealCookie('csrf_token')).toBe('new-session-csrf');
  });

  it('invalidates a pre-login in-flight refresh so its 401 cannot clear the new login', async () => {
    let rejectRefresh;
    vi.spyOn(axios, 'post').mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectRefresh = reject;
        })
    );
    document.cookie = 'csrf_token=stale-csrf; Path=/';

    const store = useAuthStore();
    const refreshPromise = refreshAccessToken();

    AuthService.login.mockImplementationOnce(async () => {
      document.cookie = 'csrf_token=fresh-login-csrf; Path=/';
      return {
        access_token: 'fresh-tok',
        user: { email: 'new@ex.com', is_verified: true },
      };
    });

    await store.login('new@ex.com', 'pw');

    rejectRefresh({ response: { status: 401 } });
    await expect(refreshPromise).rejects.toBeTruthy();

    expect(store.isAuthenticated).toBe(true);
    expect(store.email).toBe('new@ex.com');
    expect(getAccessToken()).toBe('fresh-tok');
    expect(readRealCookie('csrf_token')).toBe('fresh-login-csrf');
  });

  it('initialize() failing after a concurrent login() does not wipe the fresh session', async () => {
    let rejectInitRefresh;
    AuthService.refresh.mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectInitRefresh = reject;
        })
    );
    readCookie.mockReturnValueOnce('stale-init-csrf');
    document.cookie = 'csrf_token=stale-init-csrf; Path=/';

    const store = useAuthStore();
    const initPromise = store.initialize();

    AuthService.login.mockImplementationOnce(async () => {
      document.cookie = 'csrf_token=fresh-init-login-csrf; Path=/';
      return {
        access_token: 'fresh-init-tok',
        user: { email: 'race@ex.com', is_verified: true },
      };
    });

    await store.login('race@ex.com', 'pw');

    rejectInitRefresh(new Error('Refresh invalidated'));
    await initPromise;

    expect(store.isAuthenticated).toBe(true);
    expect(store.email).toBe('race@ex.com');
    expect(getAccessToken()).toBe('fresh-init-tok');
    expect(readRealCookie('csrf_token')).toBe('fresh-init-login-csrf');
  });
});
