import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('axios', () => ({
  default: { get: vi.fn() },
}));

vi.mock('../../services/tokenRefresh', () => ({
  API_URL: 'https://api.custom.test/api/v1',
}));

import axios from 'axios';
import { getAllVersions } from '../../utils/version';

describe('version utilities', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('requests system version from the configured API_URL', async () => {
    axios.get.mockResolvedValueOnce({
      data: {
        api: { version: '1.2.3', name: 'phentrieve-api', type: 'FastAPI' },
        cli: { version: '1.2.3', name: 'phentrieve', type: 'Python CLI' },
      },
    });

    const result = await getAllVersions();

    expect(axios.get).toHaveBeenCalledWith('https://api.custom.test/api/v1/system/version');
    expect(result.api.version).toBe('1.2.3');
    expect(result.frontend.name).toBe('phentrieve-frontend');
  });
});
