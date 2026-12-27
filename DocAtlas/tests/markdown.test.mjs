import assert from 'node:assert/strict';
import fsp from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';

import { plainTextFromInlineChildren } from '../public/js/markdown.js';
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

test('plainTextFromInlineChildren склеивает текст и пропускает разметку', () => {
  assert.equal(plainTextFromInlineChildren(null), '');
  assert.equal(
    plainTextFromInlineChildren([
      { type: 'text', content: 'Привет ' },
      { type: 'strong_open' },
      { type: 'text', content: 'мир' },
      { type: 'strong_close' },
      { type: 'softbreak' },
      { type: 'code_inline', content: 'code' },
      { type: 'image', content: 'alt', children: [{ type: 'text', content: 'ALT' }] },
      { type: 'html_inline', content: '<b>жирный</b>' },
      { type: 'math_inline', content: 'x^2' },
    ]),
    'Привет мир codeALTжирный',
  );
});

test('рендерер Markdown: id, source lines, код, Mermaid, KaTeX, DOMPurify и ссылки', async (t) => {
  const launched = await launchBrowser();
  if (!launched.browser) {
    t.skip(launched.reason);
    return;
  }
  t.after(() => launched.browser.close());

  const root = await makeTempDocs(t, 'docatlas-markdown-');
  await writeDocs(root, {
    'README.md': '# Корень\n\nТекст.\n',
    'docs/page.md': '# Страница\n\n[Гайд](guide.md#часть)\n',
    'docs/pic.png': PNG_BYTES,
  });
  const server = await startDocAtlasServer(root, [], t);

  const context = await launched.browser.newContext({
    viewport: { width: 1280, height: 900 },
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') {
      errors.push(message.text());
    }
  });
  await page.goto(`${server.origin}/`, { waitUntil: 'networkidle' });
  await page.waitForSelector('#article h1');

  const result = await page.evaluate(async () => {
    const markdown = await import('/assets/js/markdown.js');
    const source = [
      '# Заголовок',
      '',
      'Первый абзац с **жирным** и `кодом`.',
      '',
      '## Повтор',
      '',
      'Текст раздела.',
      '',
      '## Повтор',
      '',
      'Ещё текст.',
      '',
      '```js',
      'const answer = 42;',
      '```',
      '',
      '```mermaid',
      'graph TD',
      '  A --> B',
      '```',
      '',
      '$$',
      'a^2 + b^2 = c^2',
      '$$',
      '',
      'Инлайн $x^2$ и <script>window.__xss = 1</script>',
      '<img src="x.png" onerror="window.__xss = 2">',
      '',
      '- [x] готово',
      '- [ ] ещё нет',
      '',
    ].join('\n');
    const html = markdown.renderMarkdown(source);
    const container = document.createElement('div');
    container.innerHTML = html;

    const headings = [...container.querySelectorAll('h1, h2')];
    const code = container.querySelector('pre[data-language="js"]');
    const mermaid = container.querySelector('.mermaid-diagram pre.mermaid');
    const mathBlock = container.querySelector('.math-block');
    const taskInputs = [...container.querySelectorAll('input[type="checkbox"]')];
    const scripts = container.querySelectorAll('script');
    const imgWithoutAlt = container.querySelector('img');

    const linkSource = [
      '# Док',
      '',
      '[Раздел](guide.md#часть)',
      '[Внешняя](https://example.com/page)',
      '![Схема](pic.png)',
      '',
      '## Часть',
      '',
      'Текст раздела.',
      '',
    ].join('\n');
    const doc = document.createElement('div');
    doc.innerHTML = markdown.renderMarkdown(linkSource);
    markdown.rewriteDocumentUrls(doc, 'docs/page.md');
    const links = [...doc.querySelectorAll('a')];
    const image = doc.querySelector('img');

    const sections = markdown.parseSections(linkSource, 'docs/page.md');
    const emptySections = markdown.parseSections('   \n', 'docs/empty.md');
    const plainWithoutHeading = markdown.parseSections(
      'Просто текст без заголовков.\n',
      'docs/plain.md',
    );

    return {
      xss: window.__xss ?? null,
      headingIds: headings.map((heading) => heading.id),
      headingTexts: headings.map((heading) => heading.textContent),
      sourceLines: [...container.children].map((element) => ({
        tag: element.tagName,
        start: element.getAttribute('data-source-line'),
        end: element.getAttribute('data-source-line-end'),
      })),
      codeText: code?.textContent ?? '',
      codeClass: code?.querySelector('code')?.className ?? '',
      hasHighlightSpan: Boolean(code?.querySelector('.hljs-keyword, .hljs-number, .hljs-string')),
      mermaidExists: Boolean(mermaid),
      mermaidText: mermaid?.textContent ?? '',
      mathExists: Boolean(mathBlock),
      mathHasKatex: Boolean(mathBlock?.querySelector('.katex')),
      taskCount: taskInputs.length,
      taskChecked: taskInputs.map((input) => input.checked),
      scriptCount: scripts.length,
      imgWithoutAltHasHandler: imgWithoutAlt?.hasAttribute('onerror') ?? false,
      linkHrefs: links.map((link) => link.getAttribute('href')),
      externalTarget: links[1]?.getAttribute('target') ?? '',
      externalRel: links[1]?.getAttribute('rel') ?? '',
      imageSrc: image?.getAttribute('src') ?? '',
      imageLoading: image?.getAttribute('loading') ?? '',
      imageDecoding: image?.getAttribute('decoding') ?? '',
      sections: sections.map((section) => ({
        title: section.title,
        plainTitle: section.plainTitle,
        level: section.level,
        anchor: section.anchor,
        headingPath: section.headingPath,
        line: section.line,
      })),
      firstSectionText: sections[0]?.text ?? '',
      emptySectionCount: emptySections.length,
      plainSection: plainWithoutHeading[0]
        ? {
            title: plainWithoutHeading[0].title,
            anchor: plainWithoutHeading[0].anchor,
            path: plainWithoutHeading[0].path,
          }
        : null,
    };
  });

  assert.deepEqual(errors, []);
  assert.equal(result.xss, null);
  assert.deepEqual(result.headingIds, ['заголовок', 'повтор', 'повтор-1']);
  assert.deepEqual(result.headingTexts, ['Заголовок', 'Повтор', 'Повтор']);
  assert.equal(result.sourceLines[0].start, '1');
  assert.ok(result.sourceLines.some((item) => item.start === '3'));
  assert.equal(result.codeText.trim(), 'const answer = 42;');
  assert.match(result.codeClass, /\blanguage-js\b/);
  assert.equal(result.hasHighlightSpan, true);
  assert.equal(result.mermaidExists, true);
  assert.match(result.mermaidText, /A --> B/);
  assert.equal(result.mathExists, true);
  assert.equal(result.mathHasKatex, true);
  assert.equal(result.taskCount, 2);
  assert.deepEqual(result.taskChecked, [true, false]);
  assert.equal(result.scriptCount, 0);
  assert.equal(result.imgWithoutAltHasHandler, false);
  assert.equal(result.linkHrefs[0], '/doc/docs/guide.md#%D1%87%D0%B0%D1%81%D1%82%D1%8C');
  assert.equal(result.externalTarget, '_blank');
  assert.match(result.externalRel, /noopener/);
  assert.equal(result.imageSrc, '/files/docs/pic.png');
  assert.equal(result.imageLoading, 'lazy');
  assert.equal(result.imageDecoding, 'async');
  assert.deepEqual(result.sections, [
    {
      title: 'Док',
      plainTitle: 'Док',
      level: 1,
      anchor: 'док',
      headingPath: ['Док'],
      line: 1,
    },
    {
      title: 'Часть',
      plainTitle: 'Часть',
      level: 2,
      anchor: 'часть',
      headingPath: ['Док', 'Часть'],
      line: 7,
    },
  ]);
  assert.match(result.firstSectionText, /^# Док/);
  assert.equal(result.emptySectionCount, 0);
  assert.deepEqual(result.plainSection, {
    title: 'plain',
    anchor: 'введение',
    path: 'docs/plain.md',
  });
});
