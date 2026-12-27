import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildSnippet,
  createSearchIndex,
  highlightSnippet,
  parseSearchQuery,
  queryHighlightTokens,
  searchIndex,
  suggestCompletions,
} from '../public/js/search.js';

function section({
  path = 'docs/guide.md',
  title,
  level = 2,
  headingPath,
  anchor,
  text,
}) {
  return {
    path,
    title,
    plainTitle: title,
    level,
    headingPath: headingPath || ['Руководство', title],
    line: 1,
    anchor: anchor || title.toLowerCase(),
    identifier: `${path}#${anchor || title.toLowerCase()}`,
    text: text || `## ${title}\n\nТекст раздела.\n`,
  };
}

test('русская нормализация, стемминг и учёт заголовка выше текста', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Полигон',
          anchor: 'полигон',
          text: '## Полигон\n\nКраткое описание геометрии.\n',
        }),
        section({
          title: 'Обрезать',
          anchor: 'обрезать',
          text: '## Обрезать\n\nОперация меняет контур полигона.\n',
        }),
      ],
    },
  ]);

  const results = searchIndex(index, 'полигоны', { limit: 5 });
  assert.ok(results.length >= 1);
  assert.equal(results[0].section.anchor, 'полигон');

  const noStopWords = searchIndex(index, 'как в');
  assert.deepEqual(noStopWords, []);
});

test('fuzzy-вариант и префикс находят слово с опечаткой или недописанным окончанием', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Полигон',
          anchor: 'полигон',
          text: '## Полигон\n\nКонтур объекта.\n',
        }),
      ],
    },
  ]);

  const fuzzy = searchIndex(index, 'полигонн', { limit: 5 });
  assert.equal(fuzzy[0]?.section.anchor, 'полигон');
  assert.deepEqual(fuzzy[0].matchedTerms, ['полигон']);

  const prefix = searchIndex(index, 'полиг', { limit: 5 });
  assert.equal(prefix[0]?.section.anchor, 'полигон');
  assert.deepEqual(prefix[0].matchedTerms, ['полигон']);
});

test('раздел без совпадения в тексте не попадает в выдачу', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Полигон',
          anchor: 'полигон',
          text: '## Полигон\n\nПолигон задаётся точками.\n',
        }),
        section({
          title: 'Подготовка',
          anchor: 'подготовка',
          text: '## Подготовка\n\nВыполните подготовку данных.\n',
        }),
      ],
    },
  ]);

  const results = searchIndex(index, 'полигон', { limit: 5 });
  assert.equal(
    results.some((result) => result.section.anchor === 'подготовка'),
    false,
  );
  assert.equal(results[0].section.anchor, 'полигон');

  const withContext = searchIndex(index, 'полигон', {
    limit: 5,
    includeContextOnly: true,
  });
  const neighbor = withContext.find(
    (result) => result.section.anchor === 'подготовка',
  );
  assert.ok(neighbor);
  assert.deepEqual(neighbor.contextTerms, ['полигон']);
});

test('префикс с несколькими продолжениями находит все варианты', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Дистилляция',
          anchor: 'дистилляция',
          text: '## Дистилляция\n\nОписание дистилляции.\n',
        }),
        section({
          title: 'Ограничения',
          anchor: 'ограничения',
          text: '## Ограничения\n\nДистилляционный лосс требует логитов.\n',
        }),
        section({
          title: 'Пример',
          anchor: 'пример',
          text: '## Пример\n\nСоберите дистиллятор по логитам.\n',
        }),
      ],
    },
  ]);

  const results = searchIndex(index, 'дистилл', { limit: 5 });
  assert.equal(results.length, 3);
  assert.ok(results.every((result) => result.matchedTerms.length > 0));
});

test('фраза получает дополнительный вес', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Обратный порядок',
          anchor: 'обратный-порядок',
          text: '## Обратный порядок\n\nКонфигурация читает файл и сохраняет результат.\n',
        }),
        section({
          title: 'Прямой порядок',
          anchor: 'прямой-порядок',
          text: '## Прямой порядок\n\nСохраняет результат файл.\n',
        }),
      ],
    },
  ]);

  const results = searchIndex(index, 'сохраняет результат', { limit: 5 });
  assert.equal(results[0]?.section.anchor, 'прямой-порядок');
  assert.ok(results[0].score > results[1].score);
});

test('фрагмент очищает Markdown и экранирует HTML при подсветке', () => {
  const item = section({
    title: 'Безопасность',
    anchor: 'безопасность',
    text: [
      '## Безопасность',
      '',
      'Текст с <script>alert(1)</script> и [ссылкой](https://example.com).',
      '',
      'Запрос про **полигон** и `bbox`.',
    ].join('\n'),
  });

  const snippet = buildSnippet(item, 'полигон');
  assert.match(snippet, /полигон/);
  assert.doesNotMatch(snippet, /\[ссылкой\]/);
  assert.doesNotMatch(snippet, /<script>/);

  const highlighted = highlightSnippet(
    '<img src=x onerror=alert(1)> полигон',
    'полигон',
  );
  assert.doesNotMatch(highlighted, /<img/);
  assert.match(highlighted, /&lt;img/);
  assert.match(highlighted, /<mark>полигон<\/mark>/);
});

test('подсказки продолжают последнее слово и учитывают историю', () => {
  const index = createSearchIndex([
    {
      path: 'docs/a.md',
      sections: [
        section({
          title: 'Дистилляция',
          anchor: 'дистилляция',
          text: '## Дистилляция\n\nДистилляция дистилляция модели.\n',
        }),
        section({
          title: 'Дистиллятор',
          anchor: 'дистиллятор',
          text: '## Дистиллятор\n\nДистиллятор запускает обучение.\n',
        }),
        section({
          title: 'Контур',
          anchor: 'контур',
          text: '## Контур\n\nКонтур полигона задают точки.\n',
        }),
      ],
    },
  ]);

  const suggestions = suggestCompletions(index, 'дист', { limit: 8 });
  assert.ok(suggestions.length >= 2);
  assert.ok(suggestions.length <= 8);
  assert.ok(suggestions.includes('дистилляция'));
  assert.ok(suggestions.includes('дистиллятор'));

  assert.deepEqual(
    suggestCompletions(index, 'дист', { limit: 1 }).length,
    1,
  );
  assert.deepEqual(suggestCompletions(index, 'д'), []);
  assert.deepEqual(suggestCompletions(index, 'дист '), []);
  assert.deepEqual(suggestCompletions(index, 'контур'), []);
  assert.deepEqual(suggestCompletions(index, 'полигон конт'), [
    'полигон контур',
  ]);

  const withHistory = suggestCompletions(index, 'дист', {
    history: ['дистилляция в примерах', 'дистиллятор', 'контур'],
    limit: 8,
  });
  assert.equal(withHistory[0], 'дистилляция в примерах');
  assert.equal(
    withHistory.filter((item) => item.toLowerCase() === 'дистиллятор')
      .length,
    1,
  );
  assert.equal(withHistory.includes('контур'), false);
});

test('операторы поиска: точная фраза, path и фильтр по папке', () => {
  const index = createSearchIndex([
    {
      path: 'docs/guide.md',
      sections: [
        section({
          path: 'docs/guide.md',
          title: 'Установка',
          anchor: 'установка',
          headingPath: ['Руководство', 'Установка'],
          text: '## Установка\n\nНужно установить пакет и настроить проект.\n',
        }),
      ],
    },
    {
      path: 'docs/sub/deep.md',
      sections: [
        section({
          path: 'docs/sub/deep.md',
          title: 'Глубокий',
          anchor: 'глубокий',
          headingPath: ['Глубокий'],
          text: '## Глубокий\n\nПакет установки описан здесь.\n',
        }),
      ],
    },
    {
      path: 'other/readme.md',
      sections: [
        section({
          path: 'other/readme.md',
          title: 'Другое',
          anchor: 'другое',
          headingPath: ['Другое'],
          text: '## Другое\n\nПакет установить в другом месте.\n',
        }),
      ],
    },
  ]);

  assert.deepEqual(
    parseSearchQuery('"установить пакет" path:docs «настроить проект»'),
    {
      raw: '"установить пакет" path:docs «настроить проект»',
      text: '',
      phrases: ['установить пакет', 'настроить проект'],
      pathFilters: ['docs'],
    },
  );
  assert.deepEqual(
    parseSearchQuery('path:"docs/sub" полигон').pathFilters,
    ['docs/sub'],
  );

  const phrase = searchIndex(index, '"установить пакет"');
  assert.equal(phrase.length, 1);
  assert.equal(phrase[0].section.path, 'docs/guide.md');

  const withoutQuote = searchIndex(index, 'установить пакет');
  assert.ok(withoutQuote.length >= 1);

  const pathOnly = searchIndex(index, 'path:docs/sub');
  assert.deepEqual(
    pathOnly.map((result) => result.section.path),
    ['docs/sub/deep.md'],
  );

  const folder = searchIndex(index, 'установить пакет', { folder: 'docs' });
  assert.ok(folder.length >= 1);
  assert.ok(
    folder.every((result) => result.section.path.startsWith('docs/')),
  );
  assert.equal(
    folder.some((result) => result.section.path === 'other/readme.md'),
    false,
  );

  const combined = searchIndex(index, 'установить пакет path:other');
  assert.deepEqual(
    combined.map((result) => result.section.path),
    ['other/readme.md'],
  );

  assert.deepEqual(queryHighlightTokens('"установить пакет" path:docs'), [
    'установить',
    'пакет',
  ]);
});

test('подсказки path: учитывают папку и пути документов', () => {
  const index = createSearchIndex([
    {
      path: 'docs/guide.md',
      sections: [
        section({
          path: 'docs/guide.md',
          title: 'Установка',
          anchor: 'установка',
          text: '## Установка\n\nТекст.\n',
        }),
      ],
    },
    {
      path: 'docs/sub/deep.md',
      sections: [
        section({
          path: 'docs/sub/deep.md',
          title: 'Глубокий',
          anchor: 'глубокий',
          text: '## Глубокий\n\nТекст.\n',
        }),
      ],
    },
    {
      path: 'other/readme.md',
      sections: [
        section({
          path: 'other/readme.md',
          title: 'Другое',
          anchor: 'другое',
          text: '## Другое\n\nТекст.\n',
        }),
      ],
    },
  ]);

  const all = suggestCompletions(index, 'path:do', { limit: 8 });
  assert.ok(all.includes('path:docs'));
  assert.ok(all.includes('path:docs/guide.md'));
  assert.ok(all.includes('path:docs/sub/deep.md'));

  const scoped = suggestCompletions(index, 'path:do', {
    limit: 8,
    folder: 'docs/sub',
  });
  assert.deepEqual(scoped, ['path:docs/sub', 'path:docs/sub/deep.md']);

  assert.deepEqual(
    suggestCompletions(index, 'полигон path:do', { limit: 8 }),
    [
      'полигон path:docs',
      'полигон path:docs/sub',
      'полигон path:docs/guide.md',
      'полигон path:docs/sub/deep.md',
    ],
  );
});
