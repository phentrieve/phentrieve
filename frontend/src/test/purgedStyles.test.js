import { readFileSync } from 'fs';
import { resolve } from 'path';
import postcss from 'postcss';
import purgecss from '@fullhuman/postcss-purgecss';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MARK_COLOUR_COUNT, markColourClass } from '../utils/markColours';

afterEach(() => vi.unstubAllEnvs());

describe('CSS purging in production builds', () => {
  it('keeps the colour of every finding mark', async () => {
    vi.stubEnv('NODE_ENV', 'production');
    const root = resolve(import.meta.dirname, '../..');
    const { default: config } = await import('../../postcss.config.cjs?production');
    const options = config.plugins['@fullhuman/postcss-purgecss'];
    // Without the tests, which spell some of the classes out
    const content = ['src/utils/markColours.js', 'src/components/query/FullTextWorkspace.vue'];
    const css = readFileSync(resolve(root, 'src/styles/markColours.css'), 'utf8');

    const result = await postcss([
      purgecss({ ...options, content: content.map((file) => resolve(root, file)) }),
    ]).process(css, { from: undefined });

    const solidShades = [];
    result.root.walkDecls('--ph-mark-solid', ({ parent }) => solidShades.push(parent.selector));
    expect(solidShades).toEqual(
      Array.from({ length: MARK_COLOUR_COUNT }, (_, slot) => `.${markColourClass(slot)}`)
    );
  });
});
