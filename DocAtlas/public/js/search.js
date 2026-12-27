const STOP_WORDS = new Set([
  'a',
  'an',
  'for',
  'how',
  'in',
  'the',
  'to',
  'в',
  'во',
  'для',
  'есть',
  'и',
  'из',
  'или',
  'как',
  'ли',
  'можно',
  'на',
  'нужно',
  'о',
  'об',
  'по',
  'с',
  'со',
  'у',
  'что',
  'чтобы',
]);

const RUSSIAN_SUFFIXES = [
  'иями',
  'ала',
  'али',
  'ало',
  'ами',
  'ать',
  'его',
  'ете',
  'еть',
  'ешь',
  'ими',
  'ить',
  'ишь',
  'ого',
  'ому',
  'ыми',
  'яла',
  'яли',
  'яло',
  'ями',
  'ять',
  'а',
  'ам',
  'ах',
  'ая',
  'е',
  'ев',
  'ем',
  'ет',
  'и',
  'ий',
  'ие',
  'о',
  'ов',
  'ой',
  'ом',
  'у',
  'ут',
  'ы',
  'ые',
  'ь',
  'ю',
  'ют',
  'я',
  'ям',
  'ях',
  'яя',
].sort((left, right) => right.length - left.length);

const TOKEN_RE = /[\p{L}\p{N}_]+/gu;
const CAMEL_RE = /[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+/g;
const BM25_K1 = 1.5;
const BM25_B = 0.75;
const PHRASE_BOOST = 2.0;
const FUZZY_CUTOFF = 0.84;
const PREFIX_WEIGHT = 0.5;
const MAX_FUZZY_MATCHES = 2;
const MAX_PREFIX_MATCHES = 8;
const MIN_PREFIX_DIFFERENCE = 2;
const MIN_SEARCH_TOKEN_LENGTH = 4;
const MIN_PREFIX_QUERY_LENGTH = 2;
const MIN_COMPLETION_LENGTH = 2;
const DEFAULT_LIMIT = 5;
const DEFAULT_MIN_COVERAGE = 0.34;
const DEFAULT_MIN_SCORE = 0.35;

const FIELD_WEIGHTS = [6.0, 1.0, 0.5, 1.0, 0.9, 0.5];
const FIELD_NAMES = ['heading', 'body', 'path', 'ancestors', 'page', 'siblings'];
const OWN_FIELDS = new Set(['heading', 'body', 'path']);
const CONTEXT_FIELDS = new Set(['ancestors', 'page', 'siblings']);

function normalizeSearchPath(value) {
  let normalized = String(value ?? '')
    .trim()
    .replace(/\\/g, '/')
    .toLowerCase()
    .replace(/ё/g, 'е');
  normalized = normalized.replace(/^\/+/, '').replace(/^\.\//, '').replace(/\/+$/, '');
  return normalized === '.' ? '' : normalized;
}

export function parseSearchQuery(query) {
  const raw = String(query ?? '');
  const pathFilters = [];
  let rest = raw.replace(
    /(^|\s)path:(?:"([^"]*)"|'([^']*)'|([^\s]+))/gi,
    (match, lead, doubleQuoted, singleQuoted, plain) => {
      const value = normalizeSearchPath(
        doubleQuoted ?? singleQuoted ?? plain ?? '',
      );
      if (value) {
        pathFilters.push(value);
      }
      return lead;
    },
  );
  const phrases = [];
  rest = rest.replace(
    /"([^"]*)"|«([^»]*)»|“([^”]*)”/g,
    (match, doubleQuoted, angleQuoted, curlyQuoted) => {
      const value = String(
        doubleQuoted ?? angleQuoted ?? curlyQuoted ?? '',
      ).trim();
      if (value) {
        phrases.push(value);
      }
      return ' ';
    },
  );
  rest = rest
    .replace(/["“”«»]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return {
    raw,
    text: rest,
    phrases: [...new Set(phrases)],
    pathFilters: [...new Set(pathFilters)],
  };
}

function phraseSequence(phrase) {
  return tokenize(phrase).map((token) => stem(token));
}

function matchesPathConstraints(docPath, folder, pathFilters) {
  const normalized = normalizeSearchPath(docPath);
  if (folder) {
    if (
      normalized !== folder &&
      !normalized.startsWith(`${folder}/`)
    ) {
      return false;
    }
  }
  for (const filter of pathFilters) {
    if (!normalized.includes(filter)) {
      return false;
    }
  }
  return true;
}

function normaliseToken(token) {
  return token.toLowerCase().replace(/ё/g, 'е');
}

function tokenize(text, options = {}) {
  const keepStopWords = options.keepStopWords !== false;
  const splitCamel = options.splitCamel !== false;
  const result = [];
  for (const match of String(text).matchAll(TOKEN_RE)) {
    const rawToken = match[0];
    const token = normaliseToken(rawToken);
    const candidates = [token];
    for (const rawPart of rawToken.split('_')) {
      candidates.push(normaliseToken(rawPart));
      if (splitCamel) {
        for (const part of rawPart.match(CAMEL_RE) || []) {
          candidates.push(normaliseToken(part));
        }
      }
    }
    const seen = new Set();
    for (const part of candidates) {
      if (!part || seen.has(part)) {
        continue;
      }
      seen.add(part);
      if (keepStopWords || !STOP_WORDS.has(part)) {
        result.push(part);
      }
    }
  }
  return result;
}

function stem(token) {
  if (/[а-я]/.test(token)) {
    for (const suffix of RUSSIAN_SUFFIXES) {
      if (
        token.endsWith(suffix) &&
        token.length - suffix.length >= MIN_SEARCH_TOKEN_LENGTH
      ) {
        return token.slice(0, -suffix.length);
      }
    }
    return token;
  }
  for (const suffix of ['ing', 'ed', 'es', 's']) {
    if (
      token.endsWith(suffix) &&
      token.length - suffix.length >= MIN_SEARCH_TOKEN_LENGTH
    ) {
      return token.slice(0, -suffix.length);
    }
  }
  return token;
}

function increment(map, key, amount = 1) {
  map.set(key, (map.get(key) || 0) + amount);
}

function fieldStats(text) {
  const tokens = tokenize(text);
  const exact = new Map();
  const stems = new Map();
  for (const token of tokens) {
    increment(exact, token);
    increment(stems, stem(token));
  }
  return { exact, stems, length: tokens.length };
}

const EMPTY_FIELD_STATS = { exact: new Map(), stems: new Map(), length: 0 };

function entryStats(texts, sequenceText) {
  const fields = texts.map((text) => fieldStats(text));
  const sequence = tokenize(sequenceText).map((token) => stem(token));
  return { fields, sequence, siblings: [] };
}

function arraysEqual(left, right) {
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index += 1) {
    if (left[index] !== right[index]) {
      return false;
    }
  }
  return true;
}

function isPrefix(prefix, value) {
  if (prefix.length > value.length) {
    return false;
  }
  for (let index = 0; index < prefix.length; index += 1) {
    if (prefix[index] !== value[index]) {
      return false;
    }
  }
  return true;
}

function documentEntryStats(section, samePage) {
  const ancestors = samePage.filter(
    (item) =>
      item.headingPath.length < section.headingPath.length &&
      isPrefix(item.headingPath, section.headingPath),
  );
  const siblings = samePage.filter(
    (item) =>
      item.identifier !== section.identifier &&
      item.level === section.level &&
      arraysEqual(
        item.headingPath.slice(0, -1),
        section.headingPath.slice(0, -1),
      ),
  );
  const pageIntro = samePage.find((item) => item.headingPath.length === 1);
  const pageContext = [
    pageIntro ? pageIntro.text : '',
    ...samePage.map((item) => item.title),
  ].join('\n');
  const ownLines = section.text.split(/\r?\n/);
  const ownBody = ownLines.length > 1 ? ownLines.slice(1).join('\n') : '';
  const entry = entryStats(
    [
      section.title,
      ownBody,
      section.path,
      ancestors.map((item) => item.text).join('\n'),
      pageContext,
      '',
    ],
    `${section.title} ${ownBody}`,
  );
  entry.siblings = siblings.map((item) => [item.identifier, fieldStats(item.text)]);
  return entry;
}

function corpusStats(entries, weights, fieldNames) {
  const documentFrequency = new Map();
  const stemFrequency = new Map();
  const lengths = new Array(weights.length).fill(0);
  for (const entry of entries) {
    const exactTokens = new Set();
    const stemTokens = new Set();
    for (let index = 0; index < entry.fields.length; index += 1) {
      const fieldName = fieldNames[index];
      const field = entry.fields[index];
      if (fieldName === 'siblings') {
        if (entry.siblings.length > 0) {
          lengths[index] +=
            entry.siblings.reduce((sum, [, sibling]) => sum + sibling.length, 0) /
            entry.siblings.length;
        }
      } else {
        lengths[index] += field.length;
      }
      if (!['ancestors', 'page', 'siblings'].includes(fieldName)) {
        for (const token of field.exact.keys()) {
          exactTokens.add(token);
        }
        for (const token of field.stems.keys()) {
          stemTokens.add(token);
        }
      }
    }
    for (const token of exactTokens) {
      increment(documentFrequency, token);
    }
    for (const token of stemTokens) {
      increment(stemFrequency, token);
    }
  }
  const total = entries.length;
  return {
    entries,
    weights,
    fieldNames,
    documentFrequency,
    stemFrequency,
    averageLengths: lengths.map((length) => (total ? length / total : 1.0)),
  };
}

function containsSequence(sequence, phrase) {
  if (phrase.length === 0 || phrase.length > sequence.length) {
    return false;
  }
  for (let index = 0; index <= sequence.length - phrase.length; index += 1) {
    let matches = true;
    for (let offset = 0; offset < phrase.length; offset += 1) {
      if (sequence[index + offset] !== phrase[offset]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return true;
    }
  }
  return false;
}

function termScore(corpus, entry, term) {
  const tokenStem = stem(term.token);
  const useExact = entry.fields.some((field) => field.exact.get(term.token));
  const frequency = useExact
    ? corpus.documentFrequency.get(term.token) || 0
    : corpus.stemFrequency.get(tokenStem) || 0;
  if (!frequency) {
    return [0, []];
  }
  const inverseDocumentFrequency = Math.log1p(
    (corpus.entries.length - frequency + 0.5) / (frequency + 0.5),
  );
  let combinedFrequency = 0;
  const matchedFields = [];
  for (let index = 0; index < entry.fields.length; index += 1) {
    const field = entry.fields[index];
    const termFrequency = useExact
      ? field.exact.get(term.token) || 0
      : field.stems.get(tokenStem) || 0;
    if (!termFrequency) {
      continue;
    }
    matchedFields.push(corpus.fieldNames[index]);
    const averageLength = Math.max(corpus.averageLengths[index], 1.0);
    const normalisation = 1.0 - BM25_B + (BM25_B * field.length) / averageLength;
    combinedFrequency +=
      (corpus.weights[index] * termFrequency) / normalisation;
  }
  const score =
    ((combinedFrequency * (BM25_K1 + 1.0)) / (BM25_K1 + combinedFrequency)) *
    inverseDocumentFrequency;
  return [score * term.weight, matchedFields];
}

function scoreEntry(corpus, entry, concepts, phrase) {
  let score = 0;
  const matched = [];
  const contextMatched = [];
  for (const concept of concepts) {
    let best = null;
    let hasOwnMatch = false;
    for (const term of concept.terms) {
      const [termValue, fields] = termScore(corpus, entry, term);
      if (
        termValue > 0 &&
        fields.some((field) => OWN_FIELDS.has(field))
      ) {
        hasOwnMatch = true;
      }
      if (!best || termValue > best.score) {
        best = { score: termValue, fields, token: term.token };
      }
    }
    if (best && best.score > 0) {
      score += best.score;
      matched.push(best.token);
      if (
        !hasOwnMatch &&
        best.fields.some((field) => CONTEXT_FIELDS.has(field))
      ) {
        contextMatched.push(best.token);
      }
    }
  }
  const coverage = concepts.length ? matched.length / concepts.length : 0;
  if (phrase.length > 1 && containsSequence(entry.sequence, phrase)) {
    score += PHRASE_BOOST;
  }
  return [score, matched, coverage, contextMatched];
}

function compareStrings(left, right) {
  if (left < right) {
    return -1;
  }
  if (left > right) {
    return 1;
  }
  return 0;
}

function longestMatch(a, aStart, aEnd, b, bStart, bEnd) {
  let bestI = aStart;
  let bestJ = bStart;
  let bestSize = 0;
  let next = new Array(bEnd - bStart + 1).fill(0);
  for (let i = aEnd - 1; i >= aStart; i -= 1) {
    const current = new Array(bEnd - bStart + 1).fill(0);
    for (let j = bEnd - 1; j >= bStart; j -= 1) {
      if (a[i] === b[j]) {
        const size = next[j - bStart + 1] + 1;
        current[j - bStart] = size;
        if (
          size > bestSize ||
          (size === bestSize &&
            (i < bestI || (i === bestI && j < bestJ)))
        ) {
          bestSize = size;
          bestI = i;
          bestJ = j;
        }
      }
    }
    next = current;
  }
  return [bestI, bestJ, bestSize];
}

function matchingCharacterCount(
  a,
  aStart,
  aEnd,
  b,
  bStart,
  bEnd,
) {
  const [i, j, size] = longestMatch(a, aStart, aEnd, b, bStart, bEnd);
  if (size === 0) {
    return 0;
  }
  return (
    size +
    matchingCharacterCount(a, aStart, i, b, bStart, j) +
    matchingCharacterCount(a, i + size, aEnd, b, j + size, bEnd)
  );
}

function sequenceRatio(left, right) {
  const total = left.length + right.length;
  if (total === 0) {
    return 1.0;
  }
  const matches = matchingCharacterCount(
    left,
    0,
    left.length,
    right,
    0,
    right.length,
  );
  return (2.0 * matches) / total;
}

function quickRatio(left, right) {
  const total = left.length + right.length;
  if (total === 0) {
    return 1.0;
  }
  const counts = new Map();
  for (const character of left) {
    increment(counts, character);
  }
  let matches = 0;
  for (const character of right) {
    const count = counts.get(character) || 0;
    if (count > 0) {
      matches += 1;
      counts.set(character, count - 1);
    }
  }
  return (2.0 * matches) / total;
}

function closeMatches(word, possibilities, limit, cutoff) {
  const scored = [];
  for (const possibility of possibilities) {
    const total = word.length + possibility.length;
    if (total === 0) {
      continue;
    }
    if ((2.0 * Math.min(word.length, possibility.length)) / total < cutoff) {
      continue;
    }
    if (quickRatio(possibility, word) < cutoff) {
      continue;
    }
    const ratio = sequenceRatio(possibility, word);
    if (ratio >= cutoff) {
      scored.push([ratio, possibility]);
    }
  }
  scored.sort((left, right) => {
    if (right[0] !== left[0]) {
      return right[0] - left[0];
    }
    return compareStrings(right[1], left[1]);
  });
  return scored.slice(0, limit).map(([, value]) => value);
}

function isTermExisting(corpus, token) {
  const tokenStem = stem(token);
  return Boolean(
    corpus.documentFrequency.get(token) ||
      corpus.stemFrequency.get(tokenStem),
  );
}

function prefixMatches(vocabulary, token) {
  const candidates = [];
  for (const candidate of vocabulary) {
    const [shorter, longer] =
      token.length <= candidate.length
        ? [token, candidate]
        : [candidate, token];
    if (
      shorter.length >= MIN_PREFIX_QUERY_LENGTH &&
      longer.length - shorter.length >= MIN_PREFIX_DIFFERENCE &&
      longer.startsWith(shorter) &&
      token !== candidate
    ) {
      candidates.push(candidate);
    }
  }
  candidates.sort(
    (left, right) =>
      Math.abs(left.length - token.length) -
        Math.abs(right.length - token.length) ||
      compareStrings(left, right),
  );
  return candidates.slice(0, MAX_PREFIX_MATCHES);
}

function withLexicalVariants(index, concepts) {
  const result = [];
  for (const concept of concepts) {
    let expanded = concept;
    if (
      concept.terms.length === 1 &&
      concept.terms[0].token.length >= MIN_PREFIX_QUERY_LENGTH
    ) {
      const token = concept.terms[0].token;
      const termExists = isTermExisting(index.documentCorpus, token);
      const fuzzy =
        token.length >= MIN_SEARCH_TOKEN_LENGTH && !termExists
          ? closeMatches(
              token,
              index.vocabulary,
              MAX_FUZZY_MATCHES,
              FUZZY_CUTOFF,
            )
          : [];
      const prefixes = prefixMatches(index.vocabulary, token);
      if (fuzzy.length > 0 || prefixes.length > 0) {
        expanded = {
          terms: [
            {
              token,
              weight: termExists ? 1.0 : 0.8,
              origin: 'query',
            },
            ...fuzzy.map((match) => ({
              token: match,
              weight: 0.65,
              origin: 'query',
            })),
            ...prefixes.map((match) => ({
              token: match,
              weight: PREFIX_WEIGHT,
              origin: 'prefix',
            })),
          ],
        };
      }
    }
    result.push(expanded);
  }
  return result;
}

export function createSearchIndex(documents) {
  const entries = [];
  for (const document of documents) {
    const sections = document.sections || [];
    for (const section of sections) {
      const entry = documentEntryStats(section, sections);
      entry.item = section;
      entries.push(entry);
    }
  }
  const documentCorpus = corpusStats(entries, FIELD_WEIGHTS, FIELD_NAMES);
  const vocabulary = [
    ...new Set(
      [...documentCorpus.documentFrequency.keys()].filter(
        (token) =>
          token.length >= MIN_SEARCH_TOKEN_LENGTH && /^\p{L}+$/u.test(token),
      ),
    ),
  ].sort(compareStrings);
  const paths = [
    ...new Set(entries.map((entry) => entry.item.path).filter(Boolean)),
  ].sort(compareStrings);
  const folders = [
    ...new Set(
      paths.flatMap((docPath) => {
        const parts = docPath.split('/');
        const result = [];
        for (let index = 0; index < parts.length - 1; index += 1) {
          result.push(parts.slice(0, index + 1).join('/'));
        }
        return result;
      }),
    ),
  ].sort(compareStrings);
  return {
    documentCorpus,
    vocabulary,
    sections: entries.map((entry) => entry.item),
    paths,
    folders,
  };
}

export function suggestCompletions(index, query, options = {}) {
  const limit = options.limit ?? 8;
  const history = Array.isArray(options.history) ? options.history : [];
  const folder = options.folder
    ? normalizeSearchPath(options.folder)
    : '';
  const rawQuery = String(query ?? '');
  if (!rawQuery.trim() || /\s$/.test(rawQuery)) {
    return [];
  }
  const match = /([\p{L}\p{N}_]+)$/u.exec(rawQuery);
  if (!match) {
    return [];
  }
  const partialRaw = match[1];
  if (partialRaw.length < MIN_COMPLETION_LENGTH) {
    return [];
  }
  const normalize = (value) =>
    String(value).toLowerCase().replace(/ё/g, 'е');
  const partial = normalize(partialRaw);
  const prefixPart = rawQuery.slice(0, match.index);
  const seen = new Set();
  const result = [];

  for (const item of history) {
    const candidate = String(item || '').trim();
    if (
      !candidate ||
      !normalize(candidate).startsWith(normalize(rawQuery))
    ) {
      continue;
    }
    const key = normalize(candidate);
    if (seen.has(key) || candidate.length <= rawQuery.trim().length) {
      continue;
    }
    seen.add(key);
    result.push({ query: candidate, source: 'history' });
    if (result.length >= limit) {
      return result.map((entry) => entry.query);
    }
  }

  const pathMatch =
    /(^|\s)(path:)(?:"([^"]*)|'([^']*)|([^\s]*))$/i.exec(rawQuery);
  if (pathMatch && !pathMatch[3] && !pathMatch[4]) {
    const pathPartialRaw = pathMatch[5] || '';
    if (pathPartialRaw.length < MIN_COMPLETION_LENGTH) {
      return result.map((entry) => entry.query);
    }
    const pathPartial = normalizeSearchPath(pathPartialRaw);
    const before = `${rawQuery.slice(0, pathMatch.index)}${pathMatch[1]}${pathMatch[2]}`;
    const pathCandidates = [
      ...new Set([...(index.folders || []), ...(index.paths || [])]),
    ]
      .filter((candidate) => {
        if (folder && !matchesPathConstraints(candidate, folder, [])) {
          return false;
        }
        const normalized = normalizeSearchPath(candidate);
        return (
          normalized.startsWith(pathPartial) &&
          normalized !== pathPartial &&
          candidate.length > pathPartialRaw.length
        );
      })
      .sort(
        (left, right) =>
          normalizeSearchPath(left).length -
            normalizeSearchPath(right).length ||
          compareStrings(left, right),
      );
    for (const candidate of pathCandidates) {
      const query = `${before}${candidate}`;
      const key = normalize(query);
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      result.push({ query, source: 'path' });
      if (result.length >= limit) {
        break;
      }
    }
    return result.map((entry) => entry.query);
  }

  const frequency = index.documentCorpus.documentFrequency;
  const stemFrequency = index.documentCorpus.stemFrequency;
  const candidates = [];
  for (const token of index.vocabulary) {
    if (!token.startsWith(partial) || token === partial) {
      continue;
    }
    candidates.push({
      token,
      count:
        (frequency.get(token) || 0) +
        (stemFrequency.get(stem(token)) || 0),
    });
  }
  candidates.sort((left, right) => {
    if (right.count !== left.count) {
      return right.count - left.count;
    }
    if (left.token.length !== right.token.length) {
      return left.token.length - right.token.length;
    }
    return compareStrings(left.token, right.token);
  });
  for (const candidate of candidates) {
    const key = `${normalize(prefixPart.trim())} ${candidate.token}`.trim();
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    result.push({ query: `${prefixPart}${candidate.token}`, source: 'vocabulary' });
    if (result.length >= limit) {
      break;
    }
  }
  return result.map((entry) => entry.query);
}

export function searchIndex(index, query, options = {}) {
  const limit = options.limit ?? DEFAULT_LIMIT;
  const minCoverage = options.minCoverage ?? DEFAULT_MIN_COVERAGE;
  const minScore = options.minScore ?? DEFAULT_MIN_SCORE;
  const includeContextOnly = options.includeContextOnly ?? false;
  if (!query || !String(query).trim()) {
    return [];
  }
  const parsed = parseSearchQuery(query);
  const folder = options.folder ? normalizeSearchPath(options.folder) : '';
  const pathFilters = [
    ...parsed.pathFilters,
    ...(Array.isArray(options.pathFilters) ? options.pathFilters : [])
      .map(normalizeSearchPath)
      .filter(Boolean),
  ];
  const hasPathConstraints = Boolean(folder || pathFilters.length > 0);
  const scoreText = [parsed.text, ...parsed.phrases].join(' ');
  const originalTokens = [
    ...new Set(tokenize(scoreText, { keepStopWords: false })),
  ].sort(compareStrings);
  if (originalTokens.length === 0) {
    if (!hasPathConstraints) {
      return [];
    }
    const seenPaths = new Set();
    const matches = [];
    for (const entry of index.documentCorpus.entries) {
      const docPath = entry.item.path;
      if (
        seenPaths.has(docPath) ||
        !matchesPathConstraints(docPath, folder, pathFilters)
      ) {
        continue;
      }
      seenPaths.add(docPath);
      matches.push({
        section: entry.item,
        score: 0,
        matchedTerms: [],
        coverage: 0,
        contextTerms: [],
      });
    }
    matches.sort((left, right) =>
      compareStrings(left.section.path, right.section.path) ||
      left.section.line - right.section.line,
    );
    return matches.slice(0, limit);
  }
  const requiredPhrases = parsed.phrases
    .map((phrase) => phraseSequence(phrase))
    .filter((phrase) => phrase.length > 0);
  let concepts = originalTokens.map((token) => ({
    terms: [{ token, weight: 1.0, origin: 'query' }],
  }));
  concepts = withLexicalVariants(index, concepts);
  const phrase = tokenize(scoreText, { keepStopWords: false }).map((token) =>
    stem(token),
  );

  const baseScores = new Map();
  for (const entry of index.documentCorpus.entries) {
    if (
      hasPathConstraints &&
      !matchesPathConstraints(entry.item.path, folder, pathFilters)
    ) {
      continue;
    }
    if (
      requiredPhrases.some(
        (required) => !containsSequence(entry.sequence, required),
      )
    ) {
      continue;
    }
    const [score] = scoreEntry(
      index.documentCorpus,
      entry,
      concepts,
      phrase,
    );
    baseScores.set(entry.item.identifier, score);
  }

  const matches = [];
  for (const originalEntry of index.documentCorpus.entries) {
    const section = originalEntry.item;
    if (
      hasPathConstraints &&
      !matchesPathConstraints(section.path, folder, pathFilters)
    ) {
      continue;
    }
    if (
      requiredPhrases.some(
        (required) =>
          !containsSequence(originalEntry.sequence, required),
      )
    ) {
      continue;
    }
    let bestSibling = null;
    let bestSiblingScore = 0;
    for (const sibling of originalEntry.siblings) {
      const siblingScore = baseScores.get(sibling[0]) || 0;
      if (siblingScore > bestSiblingScore) {
        bestSiblingScore = siblingScore;
        bestSibling = sibling;
      }
    }
    let entry = originalEntry;
    if (bestSibling && bestSiblingScore > 0) {
      const fields = originalEntry.fields.slice();
      fields[fields.length - 1] = bestSibling[1];
      entry = { ...originalEntry, fields };
    }
    const [score, matched, coverage, contextTerms] = scoreEntry(
      index.documentCorpus,
      entry,
      concepts,
      phrase,
    );
    const prefixMatch = concepts.some((concept) =>
      concept.terms.some(
        (term) =>
          term.origin === 'prefix' && matched.includes(term.token),
      ),
    );
    const contextSet = new Set(contextTerms);
    const hasOwnMatch = matched.some((token) => !contextSet.has(token));
    if (
      (hasOwnMatch || includeContextOnly) &&
      (score >= minScore || prefixMatch) &&
      coverage >= minCoverage
    ) {
      matches.push({
        section,
        score,
        matchedTerms: [...new Set(matched)],
        coverage,
        contextTerms: [...new Set(contextTerms)],
      });
    }
  }
  matches.sort(
    (left, right) =>
      right.score - left.score ||
      compareStrings(left.section.identifier, right.section.identifier),
  );
  return matches.slice(0, limit);
}

function stripMarkdown(text) {
  let value = String(text);
  value = value.replace(/```[^\n]*\n?/g, ' ');
  value = value.replace(/~~~[^\n]*\n?/g, ' ');
  value = value.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
  value = value.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1');
  value = value.replace(/`([^`\n]+)`/g, '$1');
  value = value.replace(/<[^>]+>/g, ' ');
  value = value.replace(/^\s{0,3}#{1,6}\s+/gm, '');
  value = value.replace(/^\s*[-*+]\s+/gm, '');
  value = value.replace(/^\s*\d+\.\s+/gm, '');
  value = value.replace(/[*_~]{2,}/g, '');
  value = value.replace(/[ \t]+/g, ' ');
  value = value.replace(/\n{3,}/g, '\n\n');
  return value.trim();
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function queryHighlightTokens(query) {
  const parsed = parseSearchQuery(query);
  const text = [parsed.text, ...parsed.phrases].join(' ');
  return [
    ...new Set(
      tokenize(text, { keepStopWords: false, splitCamel: false }).filter(
        (token) => token.length >= 2 && !STOP_WORDS.has(token),
      ),
    ),
  ].sort((left, right) => right.length - left.length);
}

export function buildSnippet(section, query) {
  let body = section.text || '';
  const lines = body.split(/\r?\n/);
  if (lines.length > 1) {
    body = lines.slice(1).join('\n');
  }
  if (!body.trim()) {
    body = section.text || '';
  }
  let plain = stripMarkdown(body).replace(/\s+/g, ' ').trim();
  if (!plain) {
    return '';
  }
  const tokens = queryHighlightTokens(query);
  const lower = plain.toLowerCase().replace(/ё/g, 'е');
  let hit = -1;
  for (const token of tokens) {
    const normalizedToken = token.toLowerCase().replace(/ё/g, 'е');
    const index = lower.indexOf(normalizedToken);
    if (index >= 0 && (hit === -1 || index < hit)) {
      hit = index;
    }
  }
  const maxLength = 190;
  if (plain.length <= maxLength) {
    return plain;
  }
  let start = hit >= 0 ? Math.max(0, hit - 55) : 0;
  let end = Math.min(plain.length, start + maxLength);
  if (end === plain.length) {
    start = Math.max(0, end - maxLength);
  } else {
    const space = plain.lastIndexOf(' ', end);
    if (space > start + maxLength * 0.6) {
      end = space;
    }
  }
  if (start > 0) {
    const nextSpace = plain.indexOf(' ', start);
    if (nextSpace > 0 && nextSpace < start + 25) {
      start = nextSpace + 1;
    }
  }
  return `${start > 0 ? '…' : ''}${plain.slice(start, end).trim()}${
    end < plain.length ? '…' : ''
  }`;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function highlightSnippet(text, query) {
  const tokens = queryHighlightTokens(query);
  if (tokens.length === 0) {
    return escapeHtml(text);
  }
  const pattern = new RegExp(
    `(${tokens.map(escapeRegExp).join('|')})`,
    'giu',
  );
  const parts = String(text).split(pattern);
  return parts
    .map((part, index) =>
      index % 2 === 1 ? `<mark>${escapeHtml(part)}</mark>` : escapeHtml(part),
    )
    .join('');
}
