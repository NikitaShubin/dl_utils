import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

let cached;

function resolveSpecifier(specifier) {
  if (!specifier.startsWith('/') && !specifier.startsWith('.')) {
    return specifier;
  }
  let resolved = path.resolve(specifier);
  try {
    if (fs.statSync(resolved).isDirectory()) {
      const manifest = JSON.parse(
        fs.readFileSync(path.join(resolved, 'package.json'), 'utf8'),
      );
      const entry = manifest.exports?.['.']?.import ||
        manifest.exports?.['.']?.default ||
        manifest.module ||
        manifest.main ||
        'index.mjs';
      resolved = path.join(resolved, entry);
    }
  } catch {
    // Ошибка пути проявится при импорте.
  }
  return pathToFileURL(resolved).href;
}

export async function loadPlaywright() {
  if (cached !== undefined) {
    return cached;
  }
  const candidates = [
    process.env.DOCATLAS_PLAYWRIGHT_MODULE,
    'playwright',
    'playwright-core',
  ].filter(Boolean);
  let chromium = null;
  for (const candidate of candidates) {
    try {
      const loaded = await import(resolveSpecifier(candidate));
      chromium = loaded.chromium || loaded.default?.chromium || null;
      if (chromium) {
        break;
      }
    } catch {
      // Пробуем следующий способ загрузки.
    }
  }
  if (!chromium) {
    cached = null;
    return cached;
  }
  const executableCandidates = [
    process.env.CHROME_PATH,
    process.env.DOCATLAS_BROWSER_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  const executablePath = executableCandidates.find((candidate) =>
    fs.existsSync(candidate),
  );
  cached = { chromium, executablePath };
  return cached;
}

export async function launchBrowser() {
  const loaded = await loadPlaywright();
  if (!loaded) {
    return {
      browser: null,
      reason:
        'Playwright не найден. Установите playwright или задайте DOCATLAS_PLAYWRIGHT_MODULE.',
    };
  }
  try {
    const browser = await loaded.chromium.launch({
      executablePath: loaded.executablePath,
      args: ['--no-sandbox'],
    });
    return { browser, reason: '' };
  } catch (error) {
    return {
      browser: null,
      reason: `Браузер недоступен: ${
        error instanceof Error ? error.message : String(error)
      }`,
    };
  }
}
