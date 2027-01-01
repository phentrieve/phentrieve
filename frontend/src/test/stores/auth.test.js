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
import { useConversationStore } from '../../stores/conversation';
import { useLogStore } from '../../stores/log';
import { clearAccessToken, getAccessToken } from '../../services/authToken';
import {
  invalidateRefresh,
  refreshAccessToken,
  readCookie as readRealCookie,
} from '../../services/tokenRefresh';

describe('auth store', () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
    clearAccessToken();
    localStorage.removeItem('phentrieve-data-owner');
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

  it('initialize clears a stale persisted user when the server rejects the session', async () => {
    readCookie.mockReturnValue('csrf-1');
    AuthService.refresh.mockRejectedValue({ response: { status: 401 } });
    const store = useAuthStore();
    store.user = { email: 'stale@ex.com', is_verified: false };
    await store.initialize();
    expect(store.isAuthenticated).toBe(false);
    expect(getAccessToken()).toBe(null);
  });

  it.each([
    ['a gateway error', { response: { status: 502 } }],
    ['a network failure', new Error('Network Error')],
  ])('keeps the session on %s and restores it once the server is back', async (_name, error) => {
    vi.useFakeTimers();
    try {
      document.cookie = 'csrf_token=csrf-1; Path=/';
      readCookie.mockReturnValue('csrf-1');
      AuthService.refresh.mockRejectedValueOnce(error).mockRejectedValueOnce(error);
      const store = useAuthStore();
      store.user = { email: 'a@ex.com', is_verified: true };
      await store.initialize();
      expect(store.initialized).toBe(true);
      expect(store.email).toBe('a@ex.com');
      expect(readRealCookie('csrf_token')).toBe('csrf-1');

      AuthService.refresh.mockResolvedValue({
        access_token: 'back',
        user: { email: 'a@ex.com', is_verified: true },
      });
      await vi.advanceTimersByTimeAsync(2000);
      expect(getAccessToken()).toBe(null);
      await vi.advanceTimersByTimeAsync(5000);
      expect(getAccessToken()).toBe('back');
      await vi.advanceTimersByTimeAsync(600000);
      expect(AuthService.refresh).toHaveBeenCalledTimes(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it('stops retrying a rotated token before the server takes its reuse for theft', async () => {
    vi.useFakeTimers();
    try {
      readCookie.mockReturnValue('csrf-1');
      AuthService.refresh
        .mockRejectedValue({ response: { status: 409 } })
        .mockRejectedValueOnce(new Error('Network Error'));
      await useAuthStore().initialize();
      await vi.advanceTimersByTimeAsync(600000);
      // At 0, 2, 7 and 22 s; the grace period ends after 30 s.
      expect(AuthService.refresh).toHaveBeenCalledTimes(4);
    } finally {
      vi.useRealTimers();
    }
  });

  it('gives up restoring the session after a while, and at once after a logout', async () => {
    vi.useFakeTimers();
    try {
      readCookie.mockReturnValue('csrf-1');
      AuthService.refresh.mockRejectedValue({ response: { status: 503 } });
      const store = useAuthStore();
      await store.initialize();
      await vi.advanceTimersByTimeAsync(600000);
      expect(AuthService.refresh).toHaveBeenCalledTimes(6);

      setActivePinia(createPinia());
      AuthService.refresh.mockClear();
      const next = useAuthStore();
      await next.initialize();
      await next.logout();
      await vi.advanceTimersByTimeAsync(600000);
      expect(AuthService.refresh).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  describe('clinical data on a shared workstation', () => {
    const alice = { email: 'alice@ex.com', is_verified: true };
    const bob = { email: 'bob@ex.com', is_verified: true };

    function enterData() {
      const conversation = useConversationStore();
      conversation.addQuery({ query: 'secret note', loading: false });
      conversation.addPhenotype({ hpo_id: 'HP:0001250', label: 'Seizure' });
      return conversation;
    }

    it('is wiped when somebody else signs in after the session expired', () => {
      const store = useAuthStore();
      store.setSession('t1', alice);
      const conversation = enterData();
      store.clearSession();
      expect(conversation.queryHistory).toHaveLength(1);

      store.setSession('t2', bob);
      expect(conversation.queryHistory).toHaveLength(0);
      expect(conversation.collectedPhenotypes).toHaveLength(0);
      expect(store.email).toBe('bob@ex.com');
    });

    it('is kept when the same user signs in again', () => {
      const store = useAuthStore();
      store.setSession('t1', alice);
      const conversation = enterData();
      store.clearSession();
      store.setSession('t2', { ...alice, email: ' Alice@ex.com' });
      expect(conversation.queryHistory).toHaveLength(1);
      expect(conversation.collectedPhenotypes).toHaveLength(1);
    });

    it('is kept when it was entered before signing in', () => {
      const conversation = enterData();
      useAuthStore().setSession('t1', alice);
      expect(conversation.queryHistory).toHaveLength(1);
    });

    it('is wiped for a session saved before the owner was recorded', () => {
      const store = useAuthStore();
      store.user = alice;
      const conversation = enterData();
      store.clearSession();
      store.setSession('t2', bob);
      expect(conversation.queryHistory).toHaveLength(0);
    });

    it('is wiped by a logout without waiting for the server', () => {
      AuthService.logout.mockReturnValue(new Promise(() => {}));
      const store = useAuthStore();
      store.setSession('t1', alice);
      const conversation = enterData();
      store.logout();
      expect(conversation.queryHistory).toHaveLength(0);
      expect(conversation.collectedPhenotypes).toHaveLength(0);
      expect(AuthService.logout).toHaveBeenCalledTimes(1);
    });

    it('is wiped again after the logout request for what was entered meanwhile', async () => {
      let respond;
      AuthService.logout.mockReturnValue(new Promise((resolve) => (respond = resolve)));
      const store = useAuthStore();
      store.setSession('t1', alice);
      const loggedOut = store.logout();
      const conversation = enterData();
      respond({});
      await loggedOut;
      expect(conversation.queryHistory).toHaveLength(0);
      expect(conversation.collectedPhenotypes).toHaveLength(0);
    });

    describe('with another tab', () => {
      const signInElsewhere = (user) => localStorage.setItem('phentrieve-data-owner', user.email);

      it('is kept when its owner signs in where somebody else is remembered', () => {
        const store = useAuthStore();
        store.setSession('t1', alice);
        signInElsewhere(bob);
        const conversation = enterData();

        store.setSession('t2', bob);
        expect(conversation.queryHistory).toHaveLength(1);
        expect(conversation.collectedPhenotypes).toHaveLength(1);
      });

      it('is still wiped for somebody else after a tab with an old session has expired', () => {
        const store = useAuthStore();
        store.setSession('t1', alice);
        signInElsewhere(bob);
        store.fetchMe(); // Any change of the state is saved again
        store.clearSession();
        const conversation = enterData();

        store.setSession('t2', alice);
        expect(conversation.queryHistory).toHaveLength(0);
      });

      it('ends what this tab still holds when its user signs out there', () => {
        // Called directly: the stores of the other tests listen to the same window
        const listen = vi.spyOn(window, 'addEventListener');
        const store = useAuthStore();
        const onStorage = listen.mock.calls.find(([type]) => type === 'storage')[1];
        const ownerChanged = (newValue) => onStorage({ key: 'phentrieve-data-owner', newValue });
        const conversation = useConversationStore();
        store.setSession('t1', alice);
        const before = conversation.sessionResetCount;
        useLogStore().addLogEntry({ message: 'of alice', level: 'INFO' });

        ownerChanged(null); // the owner is removed and set again on every write
        ownerChanged('alice@ex.com');
        expect(conversation.sessionResetCount).toBe(before);

        ownerChanged('');
        expect(conversation.sessionResetCount).toBe(before + 1);
        expect(useLogStore().logs).toHaveLength(0);

        ownerChanged('bob@ex.com');
        expect(conversation.sessionResetCount).toBe(before + 1);
      });

      it('survives the end of a logout during which somebody else has signed in', async () => {
        let respond;
        AuthService.logout.mockReturnValue(new Promise((resolve) => (respond = resolve)));
        const store = useAuthStore();
        store.setSession('t1', alice);
        const loggedOut = store.logout();
        signInElsewhere(bob);
        const conversation = enterData();
        respond({});
        await loggedOut;
        store.setSession('t2', bob);
        expect(conversation.queryHistory).toHaveLength(1);
      });
    });

    it('is wiped for somebody else even if nothing can be stored', () => {
      const refuse = () => {
        throw new DOMException('blocked', 'SecurityError');
      };
      vi.stubGlobal('localStorage', { getItem: refuse, setItem: refuse, removeItem: refuse });
      const store = useAuthStore();
      store.setSession('t1', alice);
      const conversation = enterData();
      store.clearSession();
      store.setSession('t2', bob);
      expect(conversation.queryHistory).toHaveLength(0);
      vi.unstubAllGlobals();
    });

    it('is no longer attributed to a user who has logged out', async () => {
      AuthService.logout.mockResolvedValue({});
      const store = useAuthStore();
      store.setSession('t1', alice);
      await store.logout();
      const conversation = enterData();
      store.setSession('t2', bob);
      expect(conversation.queryHistory).toHaveLength(1);
    });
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
