export const DIAGNOSTICS_CONTRACT = 'docatlas.diagnostics/v1';

export function emptyDiagnosticsStore() {
  return {
    contract: DIAGNOSTICS_CONTRACT,
    status: 'unavailable',
    generatedAt: null,
    summary: null,
    issues: [],
    documents: new Map(),
    codeCoverage: null,
    raw: null,
  };
}

export function normalizeDiagnosticsEnvelope(envelope) {
  if (
    !envelope ||
    typeof envelope !== 'object' ||
    envelope.contract !== DIAGNOSTICS_CONTRACT ||
    envelope.status !== 'ready' ||
    !envelope.data ||
    typeof envelope.data !== 'object'
  ) {
    return emptyDiagnosticsStore();
  }
  const documents = new Map();
  for (const [path, value] of Object.entries(envelope.data.documents || {})) {
    if (value && typeof value === 'object') {
      documents.set(path, value);
    }
  }
  const issues = Array.isArray(envelope.data.issues)
    ? envelope.data.issues.filter((issue) => issue && typeof issue === 'object')
    : [];
  return {
    contract: DIAGNOSTICS_CONTRACT,
    status: 'ready',
    generatedAt: envelope.data.generatedAt || envelope.generatedAt || null,
    summary:
      envelope.data.summary && typeof envelope.data.summary === 'object'
        ? envelope.data.summary
        : null,
    issues,
    documents,
    codeCoverage: envelope.data.codeCoverage || null,
    raw: envelope,
  };
}

export async function fetchDiagnostics() {
  try {
    const response = await fetch('/api/diagnostics', { cache: 'no-store' });
    if (!response.ok) {
      return emptyDiagnosticsStore();
    }
    return normalizeDiagnosticsEnvelope(await response.json());
  } catch {
    return emptyDiagnosticsStore();
  }
}

export function diagnosticsForDocument(store, docPath) {
  return store && store.documents ? store.documents.get(docPath) || null : null;
}

export function formatDiagnosticsJson(store) {
  if (!store || !store.raw) {
    return '';
  }
  return JSON.stringify(store.raw, null, 2);
}
