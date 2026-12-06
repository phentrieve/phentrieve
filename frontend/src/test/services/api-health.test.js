import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

vi.mock('axios', () => ({
  default: { get: vi.fn() },
}));

vi.mock('../../services/logService', () => ({
  logService: { info: vi.fn(), debug: vi.fn(), warn: vi.fn(), error: vi.fn() },
}));

vi.mock('../../services/tokenRefresh', () => ({
  API_URL: 'https://api.custom.test/api/v1',
}));

import axios from 'axios';
import { apiHealthService } from '../../services/api-health';
import { API_URL } from '../../services/tokenRefresh';

function setHidden(hidden) {
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
}

describe('apiHealthService polling', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    axios.get.mockResolvedValue({ status: 200, data: { status: 'healthy' } });
  });

  afterEach(() => {
    apiHealthService.stopMonitoring();
    vi.useRealTimers();
    setHidden(false);
  });

  it('skips interval polls while the tab is hidden (#431)', async () => {
    setHidden(false);
    apiHealthService.startMonitoring();
    expect(axios.get).toHaveBeenCalledTimes(1); // initial check
    expect(axios.get).toHaveBeenCalledWith(`${API_URL}/health`, {
      timeout: apiHealthService.requestTimeout,
    });

    setHidden(true);
    await vi.advanceTimersByTimeAsync(apiHealthService.checkInterval * 3);
    expect(axios.get).toHaveBeenCalledTimes(1);

    setHidden(false);
    await vi.advanceTimersByTimeAsync(apiHealthService.checkInterval);
    expect(axios.get).toHaveBeenCalledTimes(2);
  });

  it('marks API disconnected when /health returns non-object SPA HTML fallback', async () => {
    axios.get.mockResolvedValueOnce({ status: 200, data: '<!DOCTYPE html><html></html>' });

    const ok = await apiHealthService.checkHealth();

    expect(ok).toBe(false);
    expect(apiHealthService.connected.value).toBe(false);
  });
});
