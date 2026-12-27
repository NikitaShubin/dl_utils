import { execFile } from 'node:child_process';
import fsp from 'node:fs/promises';
import path from 'node:path';

const SERVICE_DIRECTORIES = new Set([
  '.cache',
  '.git',
  '.hg',
  '.idea',
  '.mypy_cache',
  '.next',
  '.nox',
  '.pytest_cache',
  '.ruff_cache',
  '.svn',
  '.tox',
  '.venv',
  '.vscode',
  '__pycache__',
  'build',
  'dist',
  'env',
  'node_modules',
  'target',
  'venv',
]);

function toPosix(value) {
  return value.split(path.sep).join('/');
}

function comparePaths(left, right) {
  if (left < right) {
    return -1;
  }
  if (left > right) {
    return 1;
  }
  return 0;
}

function isMarkdown(relativePath) {
  return relativePath.toLowerCase().endsWith('.md');
}

function normalizeHomeDocument(value) {
  if (!value) {
    return null;
  }
  const normalized = path.posix.normalize(
    toPosix(String(value)).replace(/^\.\/+/, ''),
  );
  if (
    !normalized ||
    normalized === '.' ||
    normalized.startsWith('../') ||
    normalized.startsWith('/') ||
    !isMarkdown(normalized)
  ) {
    throw new Error(`Некорректный стартовый документ: ${value}`);
  }
  return normalized;
}

function isInside(parent, candidate) {
  const relative = path.relative(parent, candidate);
  return relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative);
}

async function gitTrackedMarkdown(root) {
  const stdout = await new Promise((resolve, reject) => {
    execFile(
      'git',
      ['-C', root, 'ls-files', '-z'],
      { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, timeout: 15000 },
      (error, output) => {
        if (error) {
          reject(error);
          return;
        }
        resolve(output);
      },
    );
  });
  return stdout.split('\0').filter(Boolean);
}

async function walkFilesystemMarkdown(root) {
  const result = [];
  async function walk(directory, relativeDirectory) {
    let entries;
    try {
      entries = await fsp.readdir(directory, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((left, right) => comparePaths(left.name, right.name));
    for (const entry of entries) {
      if (entry.isDirectory()) {
        if (entry.name.startsWith('.') || SERVICE_DIRECTORIES.has(entry.name)) {
          continue;
        }
        const relative = relativeDirectory
          ? `${relativeDirectory}/${entry.name}`
          : entry.name;
        await walk(path.join(directory, entry.name), relative);
        continue;
      }
      if (!entry.isFile() || entry.name.startsWith('.')) {
        continue;
      }
      if (!isMarkdown(entry.name)) {
        continue;
      }
      result.push(relativeDirectory ? `${relativeDirectory}/${entry.name}` : entry.name);
    }
  }
  await walk(root, '');
  return result;
}

async function existingDocumentsInsideRoot(rootReal, relativePaths) {
  const unique = [...new Set(relativePaths.map(toPosix))];
  const checks = await Promise.all(
    unique.map(async (relativePath) => {
      if (
        !isMarkdown(relativePath) ||
        relativePath.startsWith('/') ||
        relativePath.split('/').includes('..')
      ) {
        return null;
      }
      const fullPath = path.resolve(rootReal, relativePath);
      if (!isInside(rootReal, fullPath)) {
        return null;
      }
      try {
        const stat = await fsp.stat(fullPath);
        if (!stat.isFile()) {
          return null;
        }
        const real = await fsp.realpath(fullPath);
        if (!isInside(rootReal, real)) {
          return null;
        }
      } catch {
        return null;
      }
      return relativePath;
    }),
  );
  return checks.filter(Boolean).sort(comparePaths);
}

function stripCodeFences(text) {
  const lines = text.split(/\r?\n/);
  const kept = [];
  let fenceMarker = '';
  for (const line of lines) {
    const match = /^\s{0,3}(`{3,}|~{3,})/.exec(line);
    if (match) {
      const marker = match[1][0];
      if (!fenceMarker) {
        fenceMarker = marker;
        kept.push('');
        continue;
      }
      if (marker === fenceMarker) {
        fenceMarker = '';
        kept.push('');
        continue;
      }
    }
    if (fenceMarker) {
      kept.push('');
      continue;
    }
    kept.push(line.replace(/`+[^`\n]*`+/g, ''));
  }
  return kept.join('\n');
}

function localMarkdownTargets(text, documentPath) {
  const cleaned = stripCodeFences(text);
  const definitions = new Map();
  const lines = cleaned.split('\n');
  const bodyLines = [];
  for (const line of lines) {
    const definition = /^\s{0,3}\[([^\]]+)\]:\s*(?:<([^>\n]+)>|(\S+))/.exec(line);
    if (definition) {
      const label = definition[1].trim().toLowerCase();
      const target = definition[2] || definition[3] || '';
      if (!definitions.has(label)) {
        definitions.set(label, target);
      }
      bodyLines.push('');
    } else {
      bodyLines.push(line);
    }
  }
  const body = bodyLines.join('\n');
  const targets = [];
  const inlinePattern = /(!?)\[([^\]\n]*)\]\(\s*(?:<([^>\n]+)>|([^\s)]+))(?:\s+(?:"[^"\n]*"|'[^'\n]*'|\([^)\n]*\)))?\s*\)/g;
  let match;
  while ((match = inlinePattern.exec(body)) !== null) {
    if (match[1] === '!') {
      continue;
    }
    targets.push(match[3] || match[4] || '');
  }
  const referencePattern = /(!?)\[([^\]\n]+)\]\[([^\]\n]*)\]/g;
  while ((match = referencePattern.exec(body)) !== null) {
    if (match[1] === '!') {
      continue;
    }
    const label = (match[3] || match[2]).trim().toLowerCase();
    if (definitions.has(label)) {
      targets.push(definitions.get(label));
    }
  }
  const shortcutPattern = /(^|[^!\\])\[([^\]\n]+)\](?![(\[])/g;
  while ((match = shortcutPattern.exec(body)) !== null) {
    const label = match[2].trim().toLowerCase();
    if (definitions.has(label)) {
      targets.push(definitions.get(label));
    }
  }
  const htmlPattern = /\bhref\s*=\s*["']([^"'<>]+)["']/gi;
  while ((match = htmlPattern.exec(body)) !== null) {
    targets.push(match[1]);
  }

  const directory = path.posix.dirname(documentPath);
  const resolved = new Set();
  let sawMarkdownLink = false;
  for (const rawTarget of targets) {
    const target = rawTarget.trim().replace(/^<|>$/g, '');
    if (!target || target.startsWith('#') || target.startsWith('//')) {
      continue;
    }
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(target)) {
      continue;
    }
    const hashIndex = target.indexOf('#');
    let pathPart = hashIndex >= 0 ? target.slice(0, hashIndex) : target;
    const queryIndex = pathPart.indexOf('?');
    if (queryIndex >= 0) {
      pathPart = pathPart.slice(0, queryIndex);
    }
    pathPart = pathPart.replace(/\\/g, '/').trim();
    if (!pathPart || !isMarkdown(pathPart)) {
      continue;
    }
    sawMarkdownLink = true;
    try {
      pathPart = decodeURIComponent(pathPart);
    } catch {
      continue;
    }
    let candidate;
    if (pathPart.startsWith('/')) {
      candidate = path.posix.normalize(pathPart.slice(1));
    } else {
      candidate = path.posix.normalize(path.posix.join(directory, pathPart));
    }
    if (
      candidate === '.' ||
      candidate.startsWith('../') ||
      path.posix.isAbsolute(candidate) ||
      !isMarkdown(candidate)
    ) {
      continue;
    }
    resolved.add(candidate);
  }
  return { targets: resolved, sawMarkdownLink };
}

async function selectFromReadme(root, candidateSet, readmePath) {
  const selected = new Set([readmePath]);
  const queue = [readmePath];
  let sawMarkdownLink = false;
  while (queue.length > 0) {
    const current = queue.shift();
    const fullPath = path.resolve(root, current);
    let content = '';
    try {
      content = await fsp.readFile(fullPath, 'utf8');
    } catch {
      continue;
    }
    const links = localMarkdownTargets(content, current);
    sawMarkdownLink ||= links.sawMarkdownLink;
    for (const target of links.targets) {
      if (!candidateSet.has(target) || selected.has(target)) {
        continue;
      }
      selected.add(target);
      queue.push(target);
    }
  }
  return { selected, sawMarkdownLink };
}

export async function discoverDocuments(root, options = {}) {
  const resolvedRoot = path.resolve(root);
  const rootReal = await fsp.realpath(resolvedRoot);
  const stat = await fsp.stat(rootReal);
  if (!stat.isDirectory()) {
    throw new Error(`Корень не является папкой: ${resolvedRoot}`);
  }
  const includeAll = Boolean(options.all);
  const requestedHome = normalizeHomeDocument(
    options.homeDocument || options.readme,
  );
  let mode = 'filesystem';
  let candidates = null;
  try {
    candidates = await gitTrackedMarkdown(resolvedRoot);
    mode = 'git';
  } catch {
    candidates = await walkFilesystemMarkdown(resolvedRoot);
  }
  let available = await existingDocumentsInsideRoot(rootReal, candidates);
  if (requestedHome) {
    const explicit = await existingDocumentsInsideRoot(rootReal, [
      requestedHome,
    ]);
    if (!explicit.includes(requestedHome)) {
      throw new Error(`Стартовый документ не найден: ${requestedHome}`);
    }
    if (!available.includes(requestedHome)) {
      available = [...available, requestedHome].sort(comparePaths);
    }
  }
  const candidateSet = new Set(available);
  const readmePath =
    requestedHome ||
    (candidateSet.has('README.md') ? 'README.md' : null);

  if (includeAll) {
    return {
      root: resolvedRoot,
      mode,
      selection: 'all',
      homeDocument: readmePath || available[0] || null,
      documents: available,
    };
  }
  if (!readmePath) {
    return {
      root: resolvedRoot,
      mode,
      selection: 'fallback-no-readme',
      homeDocument: available[0] || null,
      documents: available,
    };
  }
  const { selected, sawMarkdownLink } = await selectFromReadme(
    resolvedRoot,
    candidateSet,
    readmePath,
  );
  if (!sawMarkdownLink) {
    return {
      root: resolvedRoot,
      mode,
      selection: 'fallback-no-links',
      homeDocument: readmePath,
      documents: available,
    };
  }
  const documents = [...selected].sort(comparePaths);
  return {
    root: resolvedRoot,
    mode,
    selection: 'readme',
    homeDocument: readmePath,
    documents,
  };
}

export async function readDocuments(root, relativePaths) {
  const documents = await Promise.all(
    relativePaths.map(async (relativePath) => {
      const fullPath = path.resolve(root, relativePath);
      try {
        const [stat, content] = await Promise.all([
          fsp.stat(fullPath),
          fsp.readFile(fullPath, 'utf8'),
        ]);
        return {
          path: relativePath,
          content,
          mtimeMs: stat.mtimeMs,
          size: stat.size,
        };
      } catch (error) {
        return {
          path: relativePath,
          content: '',
          mtimeMs: 0,
          size: 0,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    }),
  );
  documents.sort((left, right) => comparePaths(left.path, right.path));
  return documents;
}

export { localMarkdownTargets };
