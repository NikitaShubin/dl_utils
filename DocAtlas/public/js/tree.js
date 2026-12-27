import { buildDocUrl } from './routing.js';

export const TREE_COLLAPSED_KEY = 'docatlas:tree-collapsed';

function sortStrings(left, right) {
  return left.localeCompare(right, 'ru', { sensitivity: 'base' });
}

function sortTreeFiles(files) {
  return [...files].sort((left, right) => {
    const leftReadme = left.name.toLowerCase() === 'readme.md';
    const rightReadme = right.name.toLowerCase() === 'readme.md';
    if (leftReadme !== rightReadme) {
      return leftReadme ? -1 : 1;
    }
    return sortStrings(left.name, right.name);
  });
}

function sortTreeDirectories(directories) {
  return [...directories.values()].sort((left, right) =>
    sortStrings(left.name, right.name),
  );
}

function buildTree(paths) {
  const rootNode = { name: '', path: '', directories: new Map(), files: [] };
  for (const docPath of paths) {
    const parts = docPath.split('/');
    let node = rootNode;
    for (let index = 0; index < parts.length - 1; index += 1) {
      const part = parts[index];
      if (!node.directories.has(part)) {
        const childPath = node.path ? `${node.path}/${part}` : part;
        node.directories.set(part, {
          name: part,
          path: childPath,
          directories: new Map(),
          files: [],
        });
      }
      node = node.directories.get(part);
    }
    node.files.push({
      name: parts[parts.length - 1],
      path: docPath,
    });
  }
  return rootNode;
}

function collectOrderedPaths(node, result) {
  for (const file of sortTreeFiles(node.files)) {
    result.push(file.path);
  }
  for (const directory of sortTreeDirectories(node.directories)) {
    collectOrderedPaths(directory, result);
  }
}

export function orderedDocumentPaths(paths) {
  const result = [];
  if (!paths || paths.length === 0) {
    return result;
  }
  collectOrderedPaths(buildTree(paths), result);
  return result;
}

export function parseCollapsedFolders(raw) {
  if (raw instanceof Set) {
    return new Set([...raw].filter(Boolean).map(String));
  }
  if (Array.isArray(raw)) {
    return new Set(raw.filter(Boolean).map(String));
  }
  if (typeof raw !== 'string' || !raw.trim()) {
    return new Set();
  }
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return new Set();
    }
    return new Set(
      parsed
        .filter((item) => typeof item === 'string' && item.trim())
        .map((item) => item.trim()),
    );
  } catch {
    return new Set();
  }
}

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadCollapsedFolders(storage = defaultStorage()) {
  if (!storage) {
    return new Set();
  }
  try {
    return parseCollapsedFolders(storage.getItem(TREE_COLLAPSED_KEY));
  } catch {
    return new Set();
  }
}

export function saveCollapsedFolders(folders, storage = defaultStorage()) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(
      TREE_COLLAPSED_KEY,
      JSON.stringify([...parseCollapsedFolders(folders)].sort()),
    );
  } catch {
    // Состояние папок необязательно.
  }
}

function createFileLink(file, activePath, homeDocument) {
  const link = document.createElement('a');
  const isHome = file.path === homeDocument;
  link.className = 'tree-link';
  if (file.path === activePath) {
    link.classList.add('is-active');
    link.setAttribute('aria-current', 'page');
  }
  if (isHome) {
    link.classList.add('is-home');
  }
  link.href = buildDocUrl(file.path);
  link.dataset.docPath = file.path;
  link.title = file.path;
  const icon = document.createElement('span');
  icon.className = 'tree-file-icon';
  icon.setAttribute('aria-hidden', 'true');
  const label = document.createElement('span');
  label.className = 'tree-label';
  label.textContent = isHome && file.path === 'README.md' ? 'README.md' : file.name;
  link.append(icon, label);
  return link;
}

function appendFiles(list, files, activePath, homeDocument) {
  for (const file of sortTreeFiles(files)) {
    const item = document.createElement('li');
    item.append(createFileLink(file, activePath, homeDocument));
    list.append(item);
  }
}

function appendDirectory(
  parent,
  directory,
  activePath,
  homeDocument,
  options,
) {
  const details = document.createElement('details');
  details.className = 'tree-directory';
  details.open = !options.collapsed?.has(directory.path);
  details.dataset.folderPath = directory.path;
  const summary = document.createElement('summary');
  summary.title = directory.path;
  const summaryLabel = document.createElement('span');
  summaryLabel.textContent = directory.name;
  summary.append(summaryLabel);
  details.append(summary);
  details.addEventListener('toggle', () => {
    if (!options.collapsed) {
      return;
    }
    if (details.open) {
      if (!options.collapsed.has(directory.path)) {
        return;
      }
      options.collapsed.delete(directory.path);
    } else {
      if (options.collapsed.has(directory.path)) {
        return;
      }
      options.collapsed.add(directory.path);
    }
    options.onToggleChange?.();
  });
  const list = document.createElement('ul');
  list.className = 'tree-list';
  appendFiles(list, directory.files, activePath, homeDocument);
  for (const child of sortTreeDirectories(directory.directories)) {
    const childItem = document.createElement('li');
    appendDirectory(childItem, child, activePath, homeDocument, options);
    list.append(childItem);
  }
  details.append(list);
  parent.append(details);
}

export function renderTree(
  container,
  paths,
  activePath,
  homeDocument,
  options = {},
) {
  container.replaceChildren();
  if (!paths || paths.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'tree-empty';
    empty.textContent = 'Markdown-файлы не найдены';
    container.append(empty);
    return;
  }
  const tree = buildTree(paths);
  const list = document.createElement('ul');
  list.className = 'tree-list tree-root';
  appendFiles(list, tree.files, activePath, homeDocument);
  for (const directory of sortTreeDirectories(tree.directories)) {
    const item = document.createElement('li');
    appendDirectory(item, directory, activePath, homeDocument, options);
    list.append(item);
  }
  container.append(list);
}

export function updateActiveTreeItem(container, activePath) {
  container.querySelectorAll('.tree-link').forEach((link) => {
    const active = link.dataset.docPath === activePath;
    link.classList.toggle('is-active', active);
    if (active) {
      link.setAttribute('aria-current', 'page');
      link.scrollIntoView({ block: 'nearest' });
    } else {
      link.removeAttribute('aria-current');
    }
  });
}
