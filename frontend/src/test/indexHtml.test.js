import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

describe('frontend index.html head tags', () => {
  it('does not preload the favicon asset', () => {
    const indexHtml = readFileSync(resolve(import.meta.dirname, '../../index.html'), 'utf8');

    expect(indexHtml).not.toContain('rel="preload" href="/favicon.svg"');
    expect(indexHtml).toContain('rel="icon" href="/favicon.svg"');
  });

  it('loads theme initialization from an external script without inline executable scripts', () => {
    const indexHtml = readFileSync(resolve(import.meta.dirname, '../../index.html'), 'utf8');
    const themeInit = readFileSync(
      resolve(import.meta.dirname, '../../public/theme-init.js'),
      'utf8'
    );

    expect(indexHtml).toContain('<script src="/theme-init.js"></script>');
    expect(indexHtml).not.toMatch(/<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/i);
    expect(themeInit).toContain('phentrieve-theme');
  });

  it('keeps nginx default script-src free of unsafe-inline and uses allowlisted forwarded proto for redirects', () => {
    const nginxConf = readFileSync(resolve(import.meta.dirname, '../../nginx.conf'), 'utf8');

    expect(nginxConf).toMatch(/default\s+"[^"]*script-src 'self';/);
    expect(nginxConf).toMatch(
      /map \$http_x_forwarded_proto \$forwarded_proto\s*\{[\s\S]*?https\s+https;[\s\S]*?http\s+http;[\s\S]*?default\s+\$scheme;/
    );
    expect(nginxConf).not.toContain('proxy_redirect http:// https://;');
    // Every proxied location needs the allowlisted redirect.
    const proxied = nginxConf.match(/^\s*proxy_pass /gm);
    expect(proxied.length).toBeGreaterThan(0);
    expect(nginxConf.match(/proxy_redirect http:\/\/ \$forwarded_proto:\/\/;/g)).toHaveLength(
      proxied.length
    );
  });
});
