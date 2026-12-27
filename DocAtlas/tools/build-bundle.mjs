import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DOCATLAS_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
);
const PUBLIC_VENDOR_DIR = path.join(DOCATLAS_DIR, 'public', 'vendor');
const CHECK_MODE = process.argv.includes('--check');

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {
    stdio: 'inherit',
    ...options,
  });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`${command} завершился с кодом ${result.status}`);
  }
}

function packageVersions(tempDir) {
  const versions = {};
  for (const name of [
    'markdown-it',
    'markdown-it-footnote',
    'markdown-it-task-lists',
    'highlight.js',
    'katex',
    'dompurify',
    'mermaid',
    '@mermaid-js/layout-elk',
    'esbuild',
  ]) {
    try {
      const manifest = JSON.parse(
        fs.readFileSync(
          path.join(tempDir, 'node_modules', ...name.split('/'), 'package.json'),
          'utf8',
        ),
      );
      versions[name] = manifest.version;
    } catch {
      versions[name] = 'unknown';
    }
  }
  return versions;
}

async function hashFile(filePath) {
  const content = await fsp.readFile(filePath);
  return crypto.createHash('sha256').update(content).digest('hex');
}

async function listFiles(directory, prefix = '') {
  const entries = await fsp.readdir(directory, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const relativePath = prefix ? `${prefix}/${entry.name}` : entry.name;
    const fullPath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await listFiles(fullPath, relativePath)));
    } else if (entry.isFile()) {
      files.push(relativePath);
    }
  }
  return files.sort();
}

async function compareBundles(expectedDir, actualDir) {
  const expectedFiles = await listFiles(expectedDir);
  const actualFiles = await listFiles(actualDir).catch(() => []);
  const differences = [];
  const allFiles = [...new Set([...expectedFiles, ...actualFiles])].sort();
  for (const relativePath of allFiles) {
    const expectedPath = path.join(expectedDir, relativePath);
    const actualPath = path.join(actualDir, relativePath);
    if (!expectedFiles.includes(relativePath)) {
      differences.push(`лишний файл: ${relativePath}`);
      continue;
    }
    if (!actualFiles.includes(relativePath)) {
      differences.push(`отсутствует файл: ${relativePath}`);
      continue;
    }
    const [expectedHash, actualHash] = await Promise.all([
      hashFile(expectedPath),
      hashFile(actualPath),
    ]);
    if (expectedHash !== actualHash) {
      differences.push(`отличается файл: ${relativePath}`);
    }
  }
  return differences;
}

async function main() {
  const tempDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-bundle-'));
  try {
    for (const name of ['package.json', 'package-lock.json']) {
      await fsp.copyFile(
        path.join(DOCATLAS_DIR, name),
        path.join(tempDir, name),
      );
    }
    console.log('Установка закреплённых npm-пакетов...');
    run(
      'npm',
      ['ci', '--no-audit', '--no-fund'],
      { cwd: tempDir },
    );

    const outputDir = CHECK_MODE
      ? path.join(tempDir, 'vendor-output')
      : PUBLIC_VENDOR_DIR;

    const entryPath = path.join(tempDir, 'entry.js');
    await fsp.writeFile(
      entryPath,
      `import MarkdownIt from 'markdown-it';
import taskLists from 'markdown-it-task-lists';
import footnote from 'markdown-it-footnote';
import katex from 'katex';
import hljs from 'highlight.js';
import DOMPurify from 'dompurify';
import mermaid from 'mermaid';
import elkLayouts from '@mermaid-js/layout-elk';

mermaid.registerLayoutLoaders(elkLayouts);

window.DocAtlasVendor = {
  MarkdownIt,
  taskLists,
  footnote,
  katex,
  hljs,
  DOMPurify,
  mermaid,
};
`,
    );

    await fsp.mkdir(outputDir, { recursive: true });
    const esbuildBin = path.join(
      tempDir,
      'node_modules',
      '.bin',
      process.platform === 'win32' ? 'esbuild.cmd' : 'esbuild',
    );
    console.log('Сборка браузерного бандла...');
    run(
      esbuildBin,
      [
        entryPath,
        '--bundle',
        '--format=iife',
        '--minify',
        '--target=es2020',
        '--legal-comments=none',
        `--outfile=${path.join(outputDir, 'runtime.js')}`,
        '--define:process.env.NODE_ENV="production"',
      ],
      { cwd: tempDir },
    );

    const nodeModules = path.join(tempDir, 'node_modules');
    await fsp.copyFile(
      path.join(nodeModules, 'highlight.js', 'styles', 'github.min.css'),
      path.join(outputDir, 'highlight.css'),
    );
    await fsp.copyFile(
      path.join(nodeModules, 'katex', 'dist', 'katex.min.css'),
      path.join(outputDir, 'katex.min.css'),
    );
    const fontsSource = path.join(nodeModules, 'katex', 'dist', 'fonts');
    const fontsTarget = path.join(outputDir, 'fonts');
    await fsp.rm(fontsTarget, { recursive: true, force: true });
    await fsp.mkdir(fontsTarget, { recursive: true });
    for (const entry of await fsp.readdir(fontsSource)) {
      if (entry.endsWith('.woff2')) {
        await fsp.copyFile(
          path.join(fontsSource, entry),
          path.join(fontsTarget, entry),
        );
      }
    }

    const versions = packageVersions(tempDir);
    console.log('Версии пакетов:');
    for (const [name, version] of Object.entries(versions)) {
      console.log(`  ${name}: ${version}`);
    }
    if (CHECK_MODE) {
      const differences = await compareBundles(PUBLIC_VENDOR_DIR, outputDir);
      if (differences.length > 0) {
        throw new Error(
          `Бандл не воспроизводится:\n${differences
            .map((line) => `  ${line}`)
            .join('\n')}`,
        );
      }
      console.log('Бандл воспроизводится: файлы совпадают с public/vendor.');
      return;
    }
    const runtimeStat = await fsp.stat(path.join(outputDir, 'runtime.js'));
    console.log(
      `Готово: public/vendor/runtime.js (${(runtimeStat.size / 1024 / 1024).toFixed(2)} МБ)`,
    );
  } finally {
    await fsp.rm(tempDir, { recursive: true, force: true });
  }
}

await main();
