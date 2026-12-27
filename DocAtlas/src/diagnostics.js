import fsp from 'node:fs/promises';
import path from 'node:path';

import { createSlugger } from '../public/js/slugger.js';

const TODO_PATTERN = /\b(TODO|FIXME|XXX)\b/g;
const WORD_PATTERN = /[\p{L}\p{N}]+/gu;
const READING_WORDS_PER_MINUTE = 200;
const CODE_EXTENSIONS =
  'py|js|mjs|cjs|ts|tsx|jsx|json|jsonl|jsonc|yaml|yml|toml|ini|cfg|conf|sh|bash|zsh|md|rst|css|html|xml|sql|csv|tsv|txt|ipynb|mmd|dot|tex|java|kt|go|rs|c|h|cc|cpp|hpp|cs|rb|php|swift|scala|lua|r';
const CODE_REFERENCE_PATTERN = new RegExp(
  `(?<![\\w@:/.<{$%\\\\-])((?:\\.{1,2}\\/)?(?:[\\w.-]+\\/)*[\\w.-]+\\.(?:${CODE_EXTENSIONS}))(?![\\w/.-])`,
  'gi',
);
const IGNORED_CODE_LANGUAGES = new Set([
  'math', 'tex', 'katex', 'mermaid',
  'bash', 'sh', 'zsh', 'shell', 'console', 'shellsession',
  'powershell', 'ps1', 'cmd', 'bat',
  'text', 'plaintext', 'txt', 'markdown', 'md',
  'diff', 'json', 'yaml', 'yml', 'xml', 'csv',
]);
const ROOT_RELATIVE_EXTENSIONS = new Set(
  CODE_EXTENSIONS.split('|').map((extension) => `.${extension}`),
);
const WARNING_KINDS = new Set(['stale-code']);

function stripFenceMarkers(content) {
  const lines = content.split(/\r?\n/);
  let fenceMarker = '';
  return lines.map((line) => {
    const match = /^\s{0,3}(`{3,}|~{3,})/.exec(line);
    if (match) {
      const marker = match[1][0];
      if (!fenceMarker) {
        fenceMarker = marker;
        return '';
      }
      if (marker === fenceMarker) {
        fenceMarker = '';
        return '';
      }
    }
    if (fenceMarker) {
      return '';
    }
    return line;
  });
}

function decodeHtmlEntities(value) {
  const named = {
    amp: '&',
    lt: '<',
    gt: '>',
    quot: '"',
    apos: "'",
    nbsp: ' ',
  };
  return String(value)
    .replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, entity) => {
      if (entity[0] === '#') {
        const code =
          entity[1].toLowerCase() === 'x'
            ? Number.parseInt(entity.slice(2), 16)
            : Number.parseInt(entity.slice(1), 10);
        if (Number.isFinite(code) && code > 0 && code <= 0x10ffff) {
          try {
            return String.fromCodePoint(code);
          } catch {
            return match;
          }
        }
        return match;
      }
      return named[entity.toLowerCase()] ?? match;
    });
}

function inlinePlainText(value) {
  const underscore = '\uE000';
  let text = String(value)
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/!\[([^\]]*)\]\[[^\]]*\]/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\[[^\]]*\]/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/<((?:https?|mailto):[^>\s]+)>/gi, '$1')
    .replace(/<([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})>/g, '$1')
    .replace(/<[^>]*>/g, '')
    .replace(/\\_/g, underscore);
  text = text.replace(
    /(?<=[\p{L}\p{N}])_+(?=[\p{L}\p{N}])/gu,
    (match) => underscore.repeat(match.length),
  );
  text = text
    .replace(/[*_~]+/g, '')
    .replaceAll(underscore, '_')
    .replace(/\\([\\`*_{}[\]()#+\-.!>])/g, '$1');
  return decodeHtmlEntities(text).replace(/\s+/g, ' ').trim();
}

function extractHeadings(lines) {
  const headings = [];
  const slugger = createSlugger();
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    let match = /^\s{0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$/.exec(line);
    let level = 0;
    let rawTitle = '';
    if (match) {
      level = match[1].length;
      rawTitle = (match[2] || '').replace(/[ \t]+#+[ \t]*$/, '');
    } else if (
      line.trim() &&
      !/^\s{0,3}(?:[-*+]|\d+[.)])\s+/.test(line) &&
      index + 1 < lines.length
    ) {
      const underline = /^\s{0,3}(=+|-+)\s*$/.exec(lines[index + 1]);
      if (underline) {
        level = underline[1][0] === '=' ? 1 : 2;
        rawTitle = line.trim();
        index += 1;
      }
    }
    if (!level) {
      continue;
    }
    const plainTitle = inlinePlainText(rawTitle);
    if (!plainTitle) {
      continue;
    }
    headings.push({
      level,
      title: plainTitle,
      anchor: slugger(plainTitle),
    });
  }
  return headings;
}

function extractExplicitAnchors(lines) {
  const anchors = [];
  for (const line of lines) {
    for (const match of line.matchAll(
      /\b(?:id|name)\s*=\s*["']([^"'\s]+)["']/gi,
    )) {
      anchors.push(match[1]);
    }
  }
  return anchors;
}

function safeDecode(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

function resolveLink(rawTarget, docPath) {
  const target = String(rawTarget || '').trim().replace(/^<|>$/g, '');
  if (!target) {
    return null;
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(target) || target.startsWith('//')) {
    return { kind: 'external' };
  }
  const hashIndex = target.indexOf('#');
  const beforeHash = hashIndex >= 0 ? target.slice(0, hashIndex) : target;
  const anchor = hashIndex >= 0 ? safeDecode(target.slice(hashIndex + 1)) : '';
  const queryIndex = beforeHash.indexOf('?');
  const rawPath = (queryIndex >= 0 ? beforeHash.slice(0, queryIndex) : beforeHash)
    .replace(/\\/g, '/')
    .trim();
  if (!rawPath) {
    return {
      kind: 'anchor',
      targetPath: docPath,
      anchor,
    };
  }
  const decoded = safeDecode(rawPath);
  if (decoded.includes('\0')) {
    return { kind: 'invalid', reason: 'Некорректный путь' };
  }
  let resolved;
  if (decoded.startsWith('/')) {
    resolved = path.posix.normalize(decoded.slice(1));
  } else {
    const directory = path.posix.dirname(docPath);
    resolved = path.posix.normalize(
      directory === '.' ? decoded : `${directory}/${decoded}`,
    );
  }
  if (
    !resolved ||
    resolved === '.' ||
    resolved.startsWith('../') ||
    path.posix.isAbsolute(resolved)
  ) {
    return { kind: 'invalid', reason: 'Ссылка выходит за корень' };
  }
  if (resolved.toLowerCase().endsWith('.md')) {
    return { kind: 'document', targetPath: resolved, anchor };
  }
  return { kind: 'file', targetPath: resolved, anchor };
}

function collectMarkdownLinks(lines) {
  const links = [];
  const images = [];
  const definitions = new Map();

  for (let index = 0; index < lines.length; index += 1) {
    const definition =
      /^\s{0,3}\[([^\]]+)\]:\s*(?:<([^>\n]+)>|(\S+))/.exec(lines[index]);
    if (!definition) {
      continue;
    }
    const label = definition[1].trim().toLowerCase();
    if (!definitions.has(label)) {
      definitions.set(label, definition[2] || definition[3] || '');
    }
    lines[index] = '';
  }

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const lineNumber = index + 1;
    const inlinePattern =
      /(!?)\[([^\]\n]*)\]\(\s*(?:<([^>\n]+)>|([^\s)]+))(?:\s+(?:"[^"\n]*"|'[^'\n]*'|\([^)\n]*\)))?\s*\)/g;
    for (const match of line.matchAll(inlinePattern)) {
      const target = match[3] || match[4] || '';
      if (match[1] === '!') {
        images.push({ alt: match[2].trim(), src: target, line: lineNumber });
      } else {
        links.push({ target, line: lineNumber });
      }
    }
    const referencePattern = /(!?)\[([^\]\n]+)\]\[([^\]\n]*)\]/g;
    for (const match of line.matchAll(referencePattern)) {
      const label = (match[3] || match[2]).trim().toLowerCase();
      if (!definitions.has(label)) {
        continue;
      }
      const target = definitions.get(label);
      if (match[1] === '!') {
        images.push({ alt: match[2].trim(), src: target, line: lineNumber });
      } else {
        links.push({ target, line: lineNumber });
      }
    }
    const shortcutPattern = /(^|[^!\\])\[([^\]\n]+)\](?![(\[])/g;
    for (const match of line.matchAll(shortcutPattern)) {
      const label = match[2].trim().toLowerCase();
      if (definitions.has(label)) {
        links.push({ target: definitions.get(label), line: lineNumber });
      }
    }
    for (const match of line.matchAll(/\bhref\s*=\s*["']([^"'<>]+)["']/gi)) {
      links.push({ target: match[1], line: lineNumber });
    }
    for (const match of line.matchAll(
      /<img\b[^>]*\bsrc\s*=\s*["']([^"'<>]+)["'][^>]*>/gi,
    )) {
      const tag = match[0];
      const altMatch = /\balt\s*=\s*["']([^"']*)["']/i.exec(tag);
      images.push({
        alt: altMatch ? altMatch[1].trim() : '',
        src: match[1],
        line: lineNumber,
      });
    }
  }
  return { links, images };
}

function countTodos(lines) {
  const locations = [];
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    for (const match of line.matchAll(TODO_PATTERN)) {
      locations.push({
        marker: match[1],
        line: index + 1,
        text: line.trim().slice(0, 160),
      });
    }
  }
  return locations;
}

function extractCodeExamples(lines) {
  const examples = [];
  let fenceChar = '';
  let fenceLength = 0;
  let openLine = 0;
  let language = '';
  let buffer = [];
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    if (!fenceChar) {
      const opening = /^\s{0,3}((?:`{3,})|(?:~{3,}))\s*([^\s`]*)/.exec(line);
      if (!opening) {
        continue;
      }
      fenceChar = opening[1][0];
      fenceLength = opening[1].length;
      language = (opening[2] || '').toLowerCase();
      openLine = index + 1;
      buffer = [];
      continue;
    }
    const closing = /^\s{0,3}((?:`{3,})|(?:~{3,}))\s*$/.exec(line);
    if (
      closing &&
      closing[1][0] === fenceChar &&
      closing[1].length >= fenceLength
    ) {
      examples.push({
        line: openLine,
        language,
        code: buffer.join('\n'),
        contentStartLine: openLine + 1,
      });
      fenceChar = '';
      fenceLength = 0;
      language = '';
      openLine = 0;
      buffer = [];
      continue;
    }
    buffer.push(line);
  }
  return examples.filter(
    (example) =>
      example.code.trim() && !IGNORED_CODE_LANGUAGES.has(example.language),
  );
}

function lineIsComment(line) {
  const trimmed = line.trimStart();
  return (
    trimmed.startsWith('#') ||
    trimmed.startsWith('//') ||
    trimmed.startsWith('/*') ||
    trimmed.startsWith('*') ||
    trimmed.startsWith('<!--')
  );
}

function isPlaceholderReference(line, start, end, raw) {
  const before = start > 0 ? line[start - 1] : '';
  const after = end < line.length ? line[end] : '';
  if (before && /[<{$%\\]/.test(before)) {
    return true;
  }
  if (after && /[>}]/.test(after)) {
    return true;
  }
  return (
    /(?:^|\/)path\/to\//i.test(raw) ||
    /^(?:\.{1,2}\/)?(?:your[_-]?project|my_project|example)\//i.test(raw)
  );
}

function extractCodeReferences(example) {
  const references = [];
  const seen = new Set();
  const lines = example.code.split('\n');
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
    const line = lines[lineIndex];
    if (lineIsComment(line)) {
      continue;
    }
    for (const match of line.matchAll(CODE_REFERENCE_PATTERN)) {
      const raw = match[1];
      if (!raw || /^[a-zA-Z]:[\\/]/.test(raw)) {
        continue;
      }
      const start = match.index;
      const end = start + match[0].length;
      if (isPlaceholderReference(line, start, end, raw)) {
        continue;
      }
      if (start > 0 && /[\w.-]\s$/.test(line.slice(0, start))) {
        continue;
      }
      const key = raw.toLowerCase();
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      references.push({
        target: raw,
        line: example.contentStartLine + lineIndex,
      });
    }
  }
  return references;
}

function resolveCodeCandidates(rawTarget, docPath) {
  const normalized = rawTarget.replace(/\\/g, '/');
  const candidates = [];
  const directory = path.posix.dirname(docPath);
  const relative = path.posix.normalize(
    directory === '.' ? normalized : `${directory}/${normalized}`,
  );
  if (
    relative &&
    relative !== '.' &&
    !relative.startsWith('../') &&
    !path.posix.isAbsolute(relative)
  ) {
    candidates.push(relative);
  }
  const rooted = path.posix.normalize(
    normalized.startsWith('/') ? normalized.slice(1) : normalized.replace(/^\.\//, ''),
  );
  const extension = path.posix.extname(rooted).toLowerCase();
  if (
    rooted &&
    rooted !== '.' &&
    !rooted.startsWith('../') &&
    !path.posix.isAbsolute(rooted) &&
    ROOT_RELATIVE_EXTENSIONS.has(extension) &&
    !candidates.includes(rooted)
  ) {
    candidates.push(rooted);
  }
  return candidates;
}

async function codeReferenceStatus(rootReal, rawTarget, docPath, cache) {
  const candidates = resolveCodeCandidates(rawTarget, docPath);
  if (candidates.length === 0) {
    return 'ignored';
  }
  for (const candidate of candidates) {
    if (await fileExists(rootReal, candidate, cache)) {
      return 'valid';
    }
  }
  for (const candidate of candidates) {
    const parent = path.posix.dirname(candidate);
    if (await fileExists(rootReal, parent, cache)) {
      return 'stale';
    }
  }
  return 'ignored';
}

function safeRelativeInside(rootReal, relativePath) {
  if (
    !relativePath ||
    relativePath.includes('\0') ||
    relativePath.startsWith('/') ||
    relativePath.split('/').includes('..')
  ) {
    return null;
  }
  const fullPath = path.resolve(rootReal, relativePath);
  const relative = path.relative(rootReal, fullPath);
  if (
    !!relative &&
    !relative.startsWith('..') &&
    !path.isAbsolute(relative)
  ) {
    return fullPath;
  }
  return relative === '' ? fullPath : null;
}

async function fileExists(rootReal, relativePath, cache) {
  if (cache.has(relativePath)) {
    return cache.get(relativePath);
  }
  const fullPath = safeRelativeInside(rootReal, relativePath);
  if (!fullPath) {
    cache.set(relativePath, false);
    return false;
  }
  let result = false;
  try {
    const real = await fsp.realpath(fullPath);
    const relative = path.relative(rootReal, real);
    if (relative === '' || (!relative.startsWith('..') && !path.isAbsolute(relative))) {
      const stat = await fsp.stat(real);
      result = stat.isFile() || stat.isDirectory();
    }
  } catch {
    result = false;
  }
  cache.set(relativePath, result);
  return result;
}

export async function computeDiagnostics({
  rootReal,
  documents,
  homeDocument,
}) {
  const generatedAt = new Date().toISOString();
  const documentPaths = new Set(documents.map((document) => document.path));
  const documentData = new Map();
  const fileCache = new Map();
  const allIssues = [];
  const incoming = new Map([...documentPaths].map((docPath) => [docPath, 0]));
  const parsedDocuments = new Map();
  const codeStats = {
    examples: 0,
    examplesWithReferences: 0,
    references: 0,
    validReferences: 0,
    staleReferences: 0,
    staleExamples: 0,
    documentsWithExamples: 0,
  };

  for (const document of documents) {
    const rawLines = String(document.content || '').split(/\r?\n/);
    const codeExamples = extractCodeExamples(rawLines);
    const lines = stripFenceMarkers(document.content || '');
    const headings = extractHeadings(lines);
    const explicitAnchors = extractExplicitAnchors(lines);
    const anchors = new Set([
      ...headings.map((heading) => heading.anchor),
      ...explicitAnchors,
    ]);
    if (headings.length === 0 && (document.content || '').trim()) {
      anchors.add('введение');
    }
    const { links, images } = collectMarkdownLinks(lines);
    const todos = countTodos(lines);
    parsedDocuments.set(document.path, {
      document,
      lines,
      headings,
      anchors,
      links,
      images,
      todos,
      codeExamples,
    });
  }

  for (const document of documents) {
    const parsed = parsedDocuments.get(document.path);
    const {
      lines,
      headings,
      anchors,
      links,
      images,
      todos,
      codeExamples,
    } = parsed;
    const content = document.content || '';
    const words = (content.match(WORD_PATTERN) || []).length;
    const titleHeading = headings.find((heading) => heading.level === 1);
    const title = titleHeading
      ? titleHeading.title
      : headings[0]?.title || null;
    const issues = [];
    const brokenLinks = [];
    let outgoingLinks = 0;

    if (!titleHeading && content.trim()) {
      issues.push({
        kind: 'missing-title',
        path: document.path,
        line: 1,
        message: 'В документе нет заголовка первого уровня',
      });
    }

    for (const link of links) {
      const resolved = resolveLink(link.target, document.path);
      if (!resolved || resolved.kind === 'external') {
        continue;
      }
      outgoingLinks += 1;
      if (resolved.kind === 'invalid') {
        const issue = {
          kind: 'broken-link',
          path: document.path,
          line: link.line,
          target: link.target,
          message: resolved.reason || 'Некорректная ссылка',
        };
        issues.push(issue);
        brokenLinks.push(issue);
        continue;
      }
      if (resolved.kind === 'document') {
        if (!documentPaths.has(resolved.targetPath)) {
          const issue = {
            kind: 'broken-link',
            path: document.path,
            line: link.line,
            target: resolved.targetPath,
            anchor: resolved.anchor,
            message: `Документ не найден: ${resolved.targetPath}`,
          };
          issues.push(issue);
          brokenLinks.push(issue);
          continue;
        }
        incoming.set(
          resolved.targetPath,
          (incoming.get(resolved.targetPath) || 0) + 1,
        );
        if (resolved.anchor) {
          const targetParsed = parsedDocuments.get(resolved.targetPath);
          if (targetParsed && !targetParsed.anchors.has(resolved.anchor)) {
            const issue = {
              kind: 'broken-anchor',
              path: document.path,
              line: link.line,
              target: resolved.targetPath,
              anchor: resolved.anchor,
              message: `Якорь не найден: ${resolved.targetPath}#${resolved.anchor}`,
            };
            issues.push(issue);
          }
        }
        continue;
      }
      if (resolved.kind === 'anchor') {
        if (resolved.anchor && !anchors.has(resolved.anchor)) {
          issues.push({
            kind: 'broken-anchor',
            path: document.path,
            line: link.line,
            target: document.path,
            anchor: resolved.anchor,
            message: `Якорь не найден: #${resolved.anchor}`,
          });
        }
        continue;
      }
      if (resolved.kind === 'file') {
        const exists = await fileExists(rootReal, resolved.targetPath, fileCache);
        if (!exists) {
          const issue = {
            kind: 'missing-file',
            path: document.path,
            line: link.line,
            target: resolved.targetPath,
            message: `Файл не найден: ${resolved.targetPath}`,
          };
          issues.push(issue);
          brokenLinks.push(issue);
        }
      }
    }

    for (const image of images) {
      if (image.alt) {
        continue;
      }
      issues.push({
        kind: 'missing-alt',
        path: document.path,
        line: image.line,
        target: image.src,
        message: `У изображения нет alt-текста: ${image.src}`,
      });
    }
    for (const todo of todos) {
      issues.push({
        kind: 'todo',
        path: document.path,
        line: todo.line,
        target: todo.marker,
        message: `${todo.marker}: ${todo.text}`,
      });
    }

    if (codeExamples.length > 0) {
      codeStats.documentsWithExamples += 1;
    }
    for (const example of codeExamples) {
      codeStats.examples += 1;
      const references = extractCodeReferences(example);
      if (references.length > 0) {
        codeStats.examplesWithReferences += 1;
      }
      let exampleHasStale = false;
      for (const reference of references) {
        const status = await codeReferenceStatus(
          rootReal,
          reference.target,
          document.path,
          fileCache,
        );
        if (status === 'ignored') {
          continue;
        }
        codeStats.references += 1;
        if (status === 'valid') {
          codeStats.validReferences += 1;
          continue;
        }
        codeStats.staleReferences += 1;
        exampleHasStale = true;
        issues.push({
          kind: 'stale-code',
          path: document.path,
          line: reference.line,
          target: reference.target,
          message: `Пример кода ссылается на отсутствующий файл: ${reference.target}`,
        });
      }
      if (exampleHasStale) {
        codeStats.staleExamples += 1;
      }
    }

    documentData.set(document.path, {
      title,
      headings: headings.length,
      words,
      readingMinutes: words === 0 ? 0 : Math.ceil(words / READING_WORDS_PER_MINUTE),
      outgoingLinks,
      incomingLinks: 0,
      todos: todos.length,
      brokenLinks: brokenLinks.map((issue) => ({
        target: issue.target || '',
        line: issue.line,
        reason: issue.message,
      })),
      issues,
    });
  }

  for (const [docPath, data] of documentData) {
    const count = incoming.get(docPath) || 0;
    data.incomingLinks = count;
    if (count === 0 && docPath !== homeDocument) {
      const issue = {
        kind: 'orphan-document',
        path: docPath,
        line: 1,
        message: 'На документ нет ссылок из других документов',
      };
      data.issues.push(issue);
      allIssues.push(issue);
    }
    allIssues.push(...data.issues);
  }

  for (const issue of allIssues) {
    issue.severity = WARNING_KINDS.has(issue.kind) ? 'warning' : 'error';
  }
  allIssues.sort((left, right) => {
    if (left.path !== right.path) {
      return left.path < right.path ? -1 : 1;
    }
    if (left.line !== right.line) {
      return left.line - right.line;
    }
    return left.kind < right.kind ? -1 : left.kind > right.kind ? 1 : 0;
  });

  const countKind = (kind) =>
    allIssues.filter((issue) => issue.kind === kind).length;
  const totalWords = [...documentData.values()].reduce(
    (sum, data) => sum + data.words,
    0,
  );
  const totalReading = [...documentData.values()].reduce(
    (sum, data) => sum + data.readingMinutes,
    0,
  );
  const totalLinks = [...documentData.values()].reduce(
    (sum, data) => sum + data.outgoingLinks,
    0,
  );
  const errorCount = allIssues.filter(
    (issue) => issue.severity === 'error',
  ).length;
  const warningCount = allIssues.length - errorCount;

  return {
    generatedAt,
    summary: {
      documents: documents.length,
      words: totalWords,
      readingMinutes: totalReading,
      links: totalLinks,
      issues: allIssues.length,
      errors: errorCount,
      warnings: warningCount,
      brokenLinks: countKind('broken-link'),
      brokenAnchors: countKind('broken-anchor'),
      missingFiles: countKind('missing-file'),
      missingAlt: countKind('missing-alt'),
      missingTitles: countKind('missing-title'),
      orphanDocuments: countKind('orphan-document'),
      todos: countKind('todo'),
      staleCodeExamples: countKind('stale-code'),
      codeExamples: codeStats.examples,
    },
    issues: allIssues,
    documents: Object.fromEntries(documentData),
    codeCoverage: {
      documentsWithExamples: codeStats.documentsWithExamples,
      examples: codeStats.examples,
      examplesWithReferences: codeStats.examplesWithReferences,
      references: codeStats.references,
      validReferences: codeStats.validReferences,
      staleReferences: codeStats.staleReferences,
      staleExamples: codeStats.staleExamples,
      coverage:
        codeStats.references > 0
          ? Number(
              (codeStats.validReferences / codeStats.references).toFixed(4),
            )
          : 1,
    },
  };
}
