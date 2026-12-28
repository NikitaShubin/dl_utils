import assert from 'node:assert/strict';
import fsp from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';

import { launchBrowser } from './helpers/browser.mjs';
import {
  makeTempDocs,
  startDocAtlasServer,
  writeDocs,
} from './helpers/docatlas.mjs';

const PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgQIAH8k6WQAAAABJRU5ErkJggg==',
  'base64',
);

async function makeE2EFixture(t) {
  const root = await makeTempDocs(t, 'docatlas-e2e-');
  await writeDocs(root, {
    'README.md': [
      '# Главная',
      '',
      'Вводная страница. [Руководство](docs/guide.md) и [Вторая](docs/second.md).',
      '',
      '## Раздел главной',
      '',
      'Текст раздела.',
      '',
      '![Схема](assets/pic.png)',
      '',
      '```js',
      'const x = 1;',
      '```',
      '',
      '```mermaid',
      'graph TD; A[Начало]-->B[Конец];',
      '```',
      '',
    ].join('\n'),
    'docs/guide.md': [
      '# Руководство',
      '',
      'Вступление руководства.',
      '',
      '## Установка',
      '',
      'Нужно установить пакет и настроить проект.',
      '',
      '### Подробности установки',
      '',
      'Подробный текст про установку.',
      '',
      '## Использование',
      '',
      'Использование инструмента в работе.',
      '',
      'Битый якорь [тут](#нет-такого) и TODO: исправить.',
      '',
      '![](../assets/pic.png)',
      '',
      '```python',
      'load("src/keep.py")',
      'load("src/missing.py")',
      '```',
      '',
      '## Ещё один раздел',
      '',
      'Финальный текст руководства.',
      '',
      ...Array.from(
        { length: 30 },
        (_, index) => `Дополнительный абзац ${index + 1} для проверки прокрутки.`,
      ),
      '',
    ].join('\n'),
    'docs/second.md':
      '# Вторая страница\n\nТекст второй страницы про настройку.\n',
    'docs/sub/deep.md': '# Глубокий документ\n\nГлубокий текст.\n',
    'src/keep.py': 'VALUE = 1\n',
    'assets/pic.png': PNG_BYTES,
  });
  return root;
}

test('браузерный E2E: навигация, поиск, рендеринг, диагностика и live-reload', async (t) => {
  const launched = await launchBrowser();
  if (!launched.browser) {
    t.skip(launched.reason);
    return;
  }
  t.after(() => launched.browser.close());

  const root = await makeE2EFixture(t);
  const server = await startDocAtlasServer(root, ['--all'], t);
  const origin = server.origin;
  const context = await launched.browser.newContext({
    viewport: { width: 1440, height: 900 },
  });
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], {
    origin,
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') {
      errors.push(`console: ${message.text()}`);
    }
  });

  await page.goto(origin, { waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');

  // Web Worker собирает индекс в больших наборах под текущим CSP.
  const workerIndex = await page.evaluate(async () => {
    const builder = await import('/assets/js/search-index-builder.js');
    const documents = Array.from({ length: 30 }, (_, index) => ({
      path: `docs/worker-${index}.md`,
      sections: [
        {
          path: `docs/worker-${index}.md`,
          title: `Раздел ${index}`,
          anchor: `раздел-${index}`,
          headingPath: [`Раздел ${index}`],
          line: 1,
          text: `# Раздел ${index}\n\nТекст для проверки Worker.`,
        },
      ],
    }));
    const index = await builder.buildSearchIndex(documents, {
      WorkerImpl: window.Worker,
      workerUrl: '/assets/js/search-worker.js',
      forceWorker: true,
      timeoutMs: 5000,
    });
    return {
      paths: index.paths.length,
      folders: index.folders,
      sections: index.sections.length,
    };
  });
  assert.deepEqual(workerIndex, {
    paths: 30,
    folders: ['docs'],
    sections: 30,
  });

  // Оглавление, активный заголовок и хлебные крошки.
  assert.equal(await page.locator('#toc').isVisible(), true);
  assert.equal(
    await page.locator('#toc .toc-link').first().textContent(),
    'Главная',
  );
  const initialBounds = await page.evaluate(() => {
    const content = document
      .getElementById('content-shell')
      .getBoundingClientRect();
    const toc = document.getElementById('toc').getBoundingClientRect();
    return { contentRight: content.right, tocLeft: toc.left };
  });
  assert.ok(initialBounds.contentRight <= initialBounds.tocLeft);
  await page
    .locator('#toc .toc-link')
    .filter({ hasText: 'Раздел главной' })
    .click();
  await page.waitForFunction(
    () => decodeURIComponent(window.location.hash) === '#раздел-главной',
  );
  assert.equal(
    await page.locator('#toc .toc-link.is-active').textContent(),
    'Раздел главной',
  );
  assert.equal(await page.locator('#doc-path').textContent(), 'README.md');

  // Копирование ссылки на заголовок не меняет текст заголовка.
  const headingText = await page
    .locator('#article h2#раздел-главной')
    .textContent();
  assert.equal(headingText, 'Раздел главной');
  await page
    .locator('#article h2#раздел-главной .heading-anchor-button')
    .click();
  const headingLink = decodeURIComponent(
    await page.evaluate(() => navigator.clipboard.readText()),
  );
  assert.match(headingLink, new RegExp(`${origin}/doc/README\\.md#раздел-главной`));

  // Копирование кода.
  await page.locator('.code-copy-button').first().click();
  assert.equal(
    await page.evaluate(() => navigator.clipboard.readText()),
    'const x = 1;\n',
  );
  assert.match(
    await page.locator('.code-copy-button').first().textContent(),
    /Скопировано/,
  );

  // Ленивая загрузка изображений и увеличение по клику.
  const image = page.locator('#article img').first();
  assert.equal(await image.getAttribute('loading'), 'lazy');
  assert.equal(await image.getAttribute('decoding'), 'async');
  await page.waitForFunction(() => {
    const current = document.querySelector('#article img');
    return current && current.complete && current.naturalWidth > 0;
  });
  await image.click();
  assert.equal(await page.locator('#image-lightbox').isVisible(), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#image-lightbox').isHidden(), true);

  // Mermaid: масштаб и полноэкранный режим.
  await page.waitForSelector(
    '.mermaid-diagram.mermaid-rendered .mermaid-toolbar',
  );
  await page
    .locator('.mermaid-tool[data-mermaid-action="zoom-in"]')
    .click();
  assert.equal(
    await page.locator('.mermaid-diagram').getAttribute('data-zoom'),
    '1.25',
  );
  await page
    .locator('.mermaid-tool[data-mermaid-action="fullscreen"]')
    .click();
  assert.equal(await page.locator('.mermaid-diagram.is-fullscreen').count(), 1);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('.mermaid-diagram.is-fullscreen').count(), 0);

  // Кнопки темы и ширины меняют состояние, значок и подсказку.
  assert.equal(await page.locator('#settings-panel').count(), 0);
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  assert.equal(
    await page.locator('#theme-toggle').getAttribute('title'),
    'Тёмная тема — включить светлую',
  );
  assert.equal(
    await page.locator('[data-theme-icon="dark"]').isVisible(),
    true,
  );
  assert.equal(
    await page.locator('[data-theme-icon="light"]').isHidden(),
    true,
  );
  await page.locator('#theme-toggle').click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:theme')),
    'light',
  );
  assert.equal(
    await page.locator('#theme-toggle').getAttribute('title'),
    'Светлая тема — включить тёмную',
  );
  assert.equal(
    await page.locator('[data-theme-icon="light"]').isVisible(),
    true,
  );
  assert.equal(
    await page.locator('[data-theme-icon="dark"]').isHidden(),
    true,
  );
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  assert.equal(
    await page.locator('[data-theme-icon="light"]').isVisible(),
    true,
  );
  await page.locator('#theme-toggle').click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  assert.equal(
    await page.locator('#theme-toggle').getAttribute('title'),
    'Тёмная тема — включить светлую',
  );
  assert.equal(
    await page.locator('[data-theme-icon="dark"]').isVisible(),
    true,
  );

  assert.equal(
    await page.locator('html').getAttribute('data-content-width'),
    'normal',
  );
  assert.equal(
    await page.locator('[data-width-icon="normal"]').isVisible(),
    true,
  );
  const normalWidth = await page
    .locator('#content-shell')
    .evaluate((element) => element.getBoundingClientRect().width);
  await page.locator('#width-toggle').click();
  assert.equal(
    await page.locator('html').getAttribute('data-content-width'),
    'wide',
  );
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:content-width')),
    'wide',
  );
  assert.match(
    await page.locator('#width-toggle').getAttribute('title'),
    /Широкая ширина \(860px\)/,
  );
  assert.equal(
    await page.locator('[data-width-icon="wide"]').isVisible(),
    true,
  );
  const wideWidth = await page
    .locator('#content-shell')
    .evaluate((element) => element.getBoundingClientRect().width);
  assert.ok(wideWidth > normalWidth);
  await page.locator('#width-toggle').click();
  assert.equal(
    await page.locator('html').getAttribute('data-content-width'),
    'full',
  );
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:content-width')),
    'full',
  );
  assert.match(
    await page.locator('#width-toggle').getAttribute('title'),
    /на всю ширину/,
  );
  assert.equal(
    await page.locator('[data-width-icon="full"]').isVisible(),
    true,
  );
  const fullWidth = await page
    .locator('#content-shell')
    .evaluate((element) => element.getBoundingClientRect().width);
  assert.ok(fullWidth > wideWidth);
  const fullBounds = await page.evaluate(() => {
    const content = document
      .getElementById('content-shell')
      .getBoundingClientRect();
    const toc = document.getElementById('toc').getBoundingClientRect();
    return { contentRight: content.right, tocLeft: toc.left };
  });
  assert.ok(fullBounds.contentRight <= fullBounds.tocLeft);
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');
  assert.equal(
    await page.locator('html').getAttribute('data-content-width'),
    'full',
  );
  assert.equal(
    await page.locator('[data-width-icon="full"]').isVisible(),
    true,
  );
  await page.locator('#width-toggle').click();
  assert.equal(
    await page.locator('html').getAttribute('data-content-width'),
    'normal',
  );
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:content-width')),
    'normal',
  );
  assert.match(
    await page.locator('#width-toggle').getAttribute('title'),
    /Стандартная ширина \(620px\)/,
  );
  assert.equal(
    await page.locator('[data-width-icon="normal"]').isVisible(),
    true,
  );

  // Правое содержание сворачивается отдельно от текста и запоминает состояние.
  assert.equal(await page.locator('#toc').isVisible(), true);
  await page.locator('#toc-collapse').click();
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:toc-collapsed')),
    '1',
  );
  assert.equal(await page.locator('#toc').getAttribute('aria-hidden'), 'true');
  assert.equal(
    await page.locator('#toc-toggle').getAttribute('aria-expanded'),
    'false',
  );
  assert.match(
    await page.locator('#toc-toggle').getAttribute('title'),
    /Показать содержание/,
  );
  await page.locator('#toc-toggle').click();
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:toc-collapsed')),
    '0',
  );
  assert.equal(await page.locator('#toc').getAttribute('aria-hidden'), 'false');
  assert.equal(
    await page.locator('#toc-toggle').getAttribute('aria-expanded'),
    'true',
  );
  assert.match(
    await page.locator('#toc-toggle').getAttribute('title'),
    /Скрыть содержание/,
  );

  // Ширина правой панели меняется перетаскиванием, клавиатурой и запоминается.
  assert.equal(
    await page.locator('#toc-resizer').getAttribute('aria-valuenow'),
    '216',
  );
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '216px',
  );
  const tocResizerBox = await page.locator('#toc-resizer').boundingBox();
  assert.ok(tocResizerBox);
  const resizerX = tocResizerBox.x + tocResizerBox.width / 2;
  const resizerY = tocResizerBox.y + tocResizerBox.height / 2;
  await page.mouse.move(resizerX, resizerY);
  await page.mouse.down();
  await page.mouse.move(resizerX - 64, resizerY, { steps: 4 });
  await page.mouse.up();
  await page.waitForFunction(
    () => localStorage.getItem('docatlas:toc-width') === '280',
  );
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '280px',
  );
  const tocLayout = await page.evaluate(() => {
    const content = document
      .getElementById('content-shell')
      .getBoundingClientRect();
    const toc = document.getElementById('toc').getBoundingClientRect();
    return { contentRight: content.right, tocLeft: toc.left };
  });
  assert.ok(tocLayout.contentRight <= tocLayout.tocLeft);
  await page.locator('#toc-resizer').focus();
  await page.keyboard.press('ArrowLeft');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '296px',
  );
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:toc-width')),
    '296',
  );
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '296px',
  );
  assert.equal(
    await page.locator('#toc-resizer').getAttribute('aria-valuenow'),
    '296',
  );
  await page.locator('#toc-resizer').focus();
  await page.keyboard.press('End');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '480px',
  );
  await page.keyboard.press('Home');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '200px',
  );
  await page.locator('#toc-resizer').dblclick();
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '216px',
  );
  assert.equal(
    await page.evaluate(() => localStorage.getItem('docatlas:toc-width')),
    '216',
  );
  await page.keyboard.press('ArrowRight');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '200px',
  );
  await page.keyboard.press('ArrowLeft');
  assert.equal(
    await page.evaluate(
      () => document.documentElement.style.getPropertyValue('--toc-w'),
    ),
    '216px',
  );

  // Печать: меню из трёх вариантов и подготовка печатного представления.
  await page.evaluate(() => {
    window.__printCalls = 0;
    window.print = () => {
      window.__printCalls += 1;
    };
  });
  await page.locator('#print-toggle').click();
  await page.waitForSelector('#print-menu:not([hidden])');
  assert.equal(await page.locator('[data-print-mode]').count(), 3);
  assert.equal(await page.locator('#print-selection').isDisabled(), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#print-menu').isHidden(), true);
  assert.equal(
    await page.evaluate(() => document.activeElement?.id),
    'print-toggle',
  );

  await page.evaluate(() => {
    const paragraph = [...document.querySelectorAll('#article p')].find((p) =>
      p.textContent.includes('Вводная страница'),
    );
    const range = document.createRange();
    range.selectNodeContents(paragraph);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
  await page.locator('#print-toggle').click();
  assert.equal(await page.locator('#print-selection').isEnabled(), true);
  await page.locator('#print-selection').click();
  await page.waitForFunction(() => window.__printCalls === 1);
  const selectionPrint = await page.evaluate(() => ({
    docs: document.querySelectorAll('#print-root .print-doc').length,
    meta: document.querySelector('#print-root .print-doc-meta')?.textContent,
    text: document.querySelector('#print-root .markdown-body')?.textContent,
    buttons: document.querySelectorAll('#print-root button').length,
    prepared: document.body.classList.contains('print-prepared'),
  }));
  assert.equal(selectionPrint.docs, 1);
  assert.equal(selectionPrint.meta, 'README.md');
  assert.match(selectionPrint.text, /Вводная страница/);
  assert.equal(selectionPrint.buttons, 0);
  assert.equal(selectionPrint.prepared, true);
  await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
  assert.equal(
    await page.evaluate(() => document.getElementById('print-root').childElementCount),
    0,
  );
  assert.equal(
    await page.evaluate(() => document.body.classList.contains('print-prepared')),
    false,
  );

  await page.locator('#print-toggle').click();
  await page.locator('#print-current').click();
  await page.waitForFunction(() => window.__printCalls === 2);
  const currentPrint = await page.evaluate(() => ({
    docs: document.querySelectorAll('#print-root .print-doc').length,
    meta: document.querySelector('#print-root .print-doc-meta')?.textContent,
    heading: document.querySelector('#print-root h1')?.textContent,
    text: document.querySelector('#print-root .markdown-body')?.textContent,
    anchors: document.querySelectorAll('#print-root .heading-anchor-button').length,
    code: document.querySelector('#print-root code')?.textContent,
  }));
  assert.equal(currentPrint.docs, 1);
  assert.equal(currentPrint.meta, 'README.md');
  assert.match(currentPrint.heading, /Главная/);
  assert.match(currentPrint.text, /Раздел главной/);
  assert.doesNotMatch(currentPrint.heading, /Копировать/);
  assert.equal(currentPrint.anchors, 0);
  assert.match(currentPrint.code, /const x = 1;/);
  await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));

  await page.locator('#print-toggle').click();
  await page.locator('#print-all').click();
  await page.waitForFunction(() => window.__printCalls === 3, null, {
    timeout: 15000,
  });
  const allPrint = await page.evaluate(() => {
    const images = [...document.querySelectorAll('#print-root img')];
    return {
      docs: document.querySelectorAll('#print-root .print-doc').length,
      metas: [...document.querySelectorAll('#print-root .print-doc-meta')].map(
        (element) => element.textContent,
      ),
      text: document.querySelector('#print-root')?.textContent,
      diagrams: document.querySelectorAll(
        '#print-root .mermaid-diagram.mermaid-rendered svg',
      ).length,
      toolbars: document.querySelectorAll('#print-root .mermaid-toolbar').length,
      images: images.length,
      imagesLoaded: images.every(
        (image) => image.complete && image.naturalWidth > 0,
      ),
    };
  });
  assert.equal(allPrint.docs, 4);
  assert.deepEqual(allPrint.metas, [
    'README.md',
    'docs/guide.md',
    'docs/second.md',
    'docs/sub/deep.md',
  ]);
  assert.match(allPrint.text, /Вторая страница/);
  assert.match(allPrint.text, /Глубокий документ/);
  assert.equal(allPrint.diagrams, 1);
  assert.equal(allPrint.toolbars, 0);
  assert.equal(allPrint.images, 2);
  assert.equal(allPrint.imagesLoaded, true);
  await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));

  // Боковая панель сворачивается и запоминает состояние.
  await page.locator('#sidebar-collapse').click();
  assert.equal(
    await page.evaluate(
      () => localStorage.getItem('docatlas:sidebar-collapsed'),
    ),
    '1',
  );
  assert.equal(
    await page.locator('#sidebar').getAttribute('aria-hidden'),
    'true',
  );
  await page.locator('#menu-toggle').click();
  assert.equal(
    await page.evaluate(
      () => localStorage.getItem('docatlas:sidebar-collapsed'),
    ),
    '0',
  );

  // Свёрнутые папки сохраняются после перезагрузки.
  const docsDetails = page
    .locator('.tree-directory')
    .filter({ has: page.locator('summary', { hasText: /^docs$/ }) })
    .first();
  await docsDetails.locator(':scope > summary').click();
  await page.waitForFunction(
    () => localStorage.getItem('docatlas:tree-collapsed') === '["docs"]',
  );
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');
  const reloadedDetails = page
    .locator('.tree-directory')
    .filter({ has: page.locator('summary', { hasText: /^docs$/ }) })
    .first();
  assert.equal(await reloadedDetails.evaluate((element) => element.open), false);
  await reloadedDetails.locator(':scope > summary').click();

  // Поиск: результат, хлебные крошки, оглавление и переход между документами.
  await page.locator('#search-input').click();
  await page.locator('#search-input').fill('Руководство');
  await page.waitForSelector('.search-result');
  await page.locator('.search-result').first().click();
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/guide.md',
  );
  await page.waitForFunction(() =>
    document.querySelector('#article h1')?.textContent?.includes('Руководство'),
  );
  assert.equal(await page.locator('#doc-path').textContent(), 'docs/guide.md');
  assert.equal(
    await page.locator('#doc-path .breadcrumb-item.is-directory').textContent(),
    'docs/',
  );
  assert.equal(
    await page.locator('#doc-path .breadcrumb-item.is-current').textContent(),
    'guide.md',
  );
  assert.equal(await page.locator('#toc-inline').isVisible(), false);
  assert.equal(await page.locator('#doc-pager .pager-link').count(), 2);

  // Переход по ссылке «следующий документ» и восстановление прокрутки.
  await page
    .locator('#doc-pager .pager-link[data-doc-path="docs/second.md"]')
    .click();
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/second.md',
  );
  await page.waitForFunction(() =>
    document.querySelector('#article h1')?.textContent?.includes('Вторая страница'),
  );
  await page
    .locator('#doc-pager .pager-link[data-doc-path="docs/guide.md"]')
    .click();
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/guide.md',
  );
  await page.waitForFunction(() =>
    document.querySelector('#article h1')?.textContent?.includes('Руководство'),
  );
  await page.evaluate(() => window.scrollTo(0, 300));
  await page.waitForFunction(
    () =>
      JSON.parse(localStorage.getItem('docatlas:scroll-positions') || '{}')[
        'docs/guide.md'
      ] >= 250,
  );
  await page.evaluate(() => {
    document
      .querySelector('#doc-pager .pager-link[data-doc-path="docs/second.md"]')
      .click();
  });
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/second.md',
  );
  await page.evaluate(() => {
    document
      .querySelector('#doc-pager .pager-link[data-doc-path="docs/guide.md"]')
      .click();
  });
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/guide.md',
  );
  await page.waitForFunction(
    () => document.querySelector('#article h1')?.textContent?.includes('Руководство'),
  );
  await page.waitForFunction(() => Math.abs(window.scrollY - 300) < 25);

  // Операторы поиска: точная фраза, фильтр по папке, path: и подсветка.
  await page.locator('#search-input').click();
  await page.locator('#search-input').fill('"установить пакет"');
  await page.waitForSelector('.search-result');
  assert.match(
    await page.locator('.search-result').first().textContent(),
    /Установка/,
  );
  await page.locator('#search-folder').selectOption('docs');
  await page.waitForFunction(
    () => document.querySelectorAll('.search-result').length === 1,
  );
  await page.locator('#search-folder').selectOption('');
  await page.locator('#search-input').fill('path:docs/sub');
  await page.waitForFunction(() =>
    document.querySelector('.search-result-path')?.textContent?.includes(
      'docs/sub/deep.md',
    ),
  );
  await page.locator('.search-result').first().click();
  await page.waitForFunction(
    () => window.location.pathname === '/doc/docs/sub/deep.md',
  );
  await page.waitForFunction(() =>
    document.querySelector('#article h1')?.textContent?.includes('Глубокий'),
  );

  await page.locator('#search-input').click();
  await page.locator('#search-input').fill('"установить пакет"');
  await page.waitForSelector('.search-result');
  await page.locator('.search-result').first().click();
  await page.waitForFunction(
    () =>
      window.location.pathname === '/doc/docs/guide.md' &&
      window.location.hash.length > 1,
  );
  await page.waitForSelector('mark.search-hit');
  assert.match(
    await page.locator('mark.search-hit').first().textContent(),
    /установить/i,
  );

  // История поиска и Escape.
  const history = JSON.parse(
    await page.evaluate(() =>
      localStorage.getItem('docatlas:search-history'),
    ),
  );
  assert.ok(history.includes('"установить пакет"'));
  await page.locator('#search-input').click();
  await page.locator('#search-input').fill('Поиск с Escape');
  await page.waitForSelector('#search-panel:not([hidden])');
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#search-panel').isHidden(), true);
  assert.equal(
    await page.locator('#search-input').inputValue(),
    'Поиск с Escape',
  );

  // Диагностика: список проблем, JSON и переход к строке.
  await page.waitForFunction(
    () => !document.getElementById('diagnostics-badge').hidden,
  );
  await page.locator('#diagnostics-toggle').click();
  await page.waitForSelector('#diagnostics-panel:not([hidden])');
  await page.waitForSelector('.diagnostics-issue');
  assert.match(
    await page.locator('.diagnostics-issue').first().textContent(),
    /docs\/guide\.md/,
  );

  // Карточки типов фильтруют список, поддерживают несколько типов и подсказки.
  const totalIssues = await page.locator('.diagnostics-issue').count();
  assert.ok(totalIssues >= 4);
  const missingAltCard = page.locator(
    '.diagnostics-card[data-filter-kind="missing-alt"]',
  );
  assert.match(await missingAltCard.getAttribute('title'), /альтернатив/i);
  await missingAltCard.click();
  assert.equal(await missingAltCard.getAttribute('aria-pressed'), 'true');
  await page.waitForFunction(() => {
    const items = [...document.querySelectorAll('.diagnostics-issue')];
    return (
      items.length > 0 &&
      items.every(
        (item) => item.dataset.kind === 'missing-alt',
      )
    );
  });
  const missingAltCount = await page.locator('.diagnostics-issue').count();
  assert.equal(
    missingAltCount,
    Number(await missingAltCard.locator('.diagnostics-card-value').textContent()),
  );

  const brokenAnchorCard = page.locator(
    '.diagnostics-card[data-filter-kind="broken-anchor"]',
  );
  await brokenAnchorCard.click();
  assert.equal(await brokenAnchorCard.getAttribute('aria-pressed'), 'true');
  await page.waitForFunction(() => {
    const items = [...document.querySelectorAll('.diagnostics-issue')];
    return (
      items.length > 1 &&
      items.every((item) =>
        ['missing-alt', 'broken-anchor'].includes(item.dataset.kind),
      )
    );
  });
  assert.equal(
    await page.locator('.diagnostics-issue').count(),
    missingAltCount +
      Number(await brokenAnchorCard.locator('.diagnostics-card-value').textContent()),
  );

  await missingAltCard.click();
  await brokenAnchorCard.click();
  assert.equal(await missingAltCard.getAttribute('aria-pressed'), 'false');
  assert.equal(await brokenAnchorCard.getAttribute('aria-pressed'), 'false');
  await page.waitForFunction(
    (expected) =>
      document.querySelectorAll('.diagnostics-issue').length === expected,
    totalIssues,
  );

  const staleCard = page.locator(
    '.diagnostics-card[data-filter-kind="stale-code"]',
  );
  await staleCard.click();
  await page.waitForSelector('.diagnostics-issue.is-warning');
  assert.equal(await page.locator('.diagnostics-issue').count(), 1);
  assert.equal(
    await page.locator('.diagnostics-issue').getAttribute('data-severity'),
    'warning',
  );
  assert.match(await staleCard.getAttribute('title'), /Предупреждение/);
  await staleCard.click();

  const emptyFilterCard = page.locator(
    '.diagnostics-card[data-filter-kind="broken-link"]',
  );
  await emptyFilterCard.click();
  await page.waitForSelector('.diagnostics-empty');
  assert.match(
    await page.locator('.diagnostics-empty').textContent(),
    /выбранных типов/,
  );
  await emptyFilterCard.click();
  await page.waitForFunction(
    (expected) =>
      document.querySelectorAll('.diagnostics-issue').length === expected,
    totalIssues,
  );

  await page.locator('#diagnostics-tab-json').click();
  assert.match(
    await page.locator('#diagnostics-json').textContent(),
    /docatlas\.diagnostics\/v1/,
  );
  await page.locator('#diagnostics-tab-issues').click();
  await page.locator('.diagnostics-issue').first().click();
  await page.waitForSelector('.source-line-highlight');
  assert.equal(await page.locator('#diagnostics-panel').isHidden(), true);

  // Live-reload по SSE после изменения файла.
  await page.goto(`${origin}/doc/docs/second.md`, {
    waitUntil: 'networkidle',
  });
  await page.waitForSelector('#article h1');
  await fsp.writeFile(
    path.join(root, 'docs', 'second.md'),
    '# Вторая страница\n\nОбновлённый текст страницы.\n',
    'utf8',
  );
  await page.waitForFunction(
    () =>
      document
        .getElementById('article')
        .textContent.includes('Обновлённый текст'),
    null,
    { timeout: 8000 },
  );

  assert.deepEqual(errors, []);
});
