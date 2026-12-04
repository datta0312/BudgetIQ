import test from 'node:test';
import assert from 'node:assert/strict';
import { groupSources, cleanAnswerText, sanitizeUserError } from './src/utils/citationUtils.js';

test('groupSources consolidates chunks from the same document with unique, sorted pages', () => {
  const mockChunks = [
    {
      doc: 'Union Budget Speech 2026-27',
      document_id: 'bs-2026-27',
      year: '2026-27',
      page: 'Page 5',
      page_number: 5,
      excerpt: 'Excerpt on page 5.',
      chunk_id: 'bs-2026-27-c0005',
      similarity_score: 0.65,
    },
    {
      doc: 'Union Budget Speech 2026-27',
      document_id: 'bs-2026-27',
      year: '2026-27',
      page: 'Page 1',
      page_number: 1,
      excerpt: 'Excerpt on page 1.',
      chunk_id: 'bs-2026-27-c0001',
      similarity_score: 0.72,
    },
    {
      doc: 'Union Budget Speech 2026-27',
      document_id: 'bs-2026-27',
      year: '2026-27',
      page: 'Page 5',
      page_number: 5,
      excerpt: 'Second excerpt on page 5.',
      chunk_id: 'bs-2026-27-c0006',
      similarity_score: 0.68,
    },
  ];

  const grouped = groupSources(mockChunks);
  assert.equal(grouped.length, 1, 'Should consolidate into a single document group');
  const g = grouped[0];
  assert.equal(g.document_id, 'bs-2026-27');
  assert.deepEqual(g.pages, [1, 5], 'Pages should be sorted and deduplicated');
  assert.equal(g.pagesLabel, 'Pages 1, 5');
  assert.equal(g.citationTitle, 'Union Budget Speech 2026-27 — Pages 1, 5');
  assert.equal(g.similarity_score, 0.72, 'Should track maximum similarity score');
  assert.equal(g.excerpts.length, 3, 'All distinct excerpts should be preserved');
});

test('groupSources keeps citations from different documents separate', () => {
  const mockChunks = [
    {
      doc: 'Budget at a Glance 2026-27',
      document_id: 'bag-2026-27',
      year: '2026-27',
      page: 'Page 3',
      page_number: 3,
      excerpt: 'Deficit metrics.',
      chunk_id: 'bag-2026-27-c0007',
    },
    {
      doc: 'Key to Budget Documents 2026-27',
      document_id: 'key-2026-27',
      year: '2026-27',
      page: 'Page 2',
      page_number: 2,
      excerpt: 'List of documents.',
      chunk_id: 'key-2026-27-c0002',
    },
  ];

  const grouped = groupSources(mockChunks);
  assert.equal(grouped.length, 2, 'Different documents must remain separate');
  assert.equal(grouped[0].document_id, 'bag-2026-27');
  assert.equal(grouped[1].document_id, 'key-2026-27');
});

test('groupSources parses multiple pages from string representations like "Pages 22, 23"', () => {
  const mockChunks = [
    {
      doc: 'Budget Speech 2026-27',
      document_id: 'bs-2026-27',
      year: '2026-27',
      page: 'Pages 22, 23',
      excerpt: 'Multi-page excerpt.',
    },
  ];

  const grouped = groupSources(mockChunks);
  assert.equal(grouped.length, 1);
  assert.deepEqual(grouped[0].pages, [22, 23], 'Should capture all page numbers from string');
  assert.equal(grouped[0].pagesLabel, 'Pages 22, 23');
});

test('cleanAnswerText removes all forms of raw chunk IDs', () => {
  const rawTexts = [
    'Here is the fiscal deficit (Chunk ID: bs-2026-27-c0001) for this year.',
    'According to chunk_12345, the expenditure increased.',
    'The allocation is ₹10,000 crore (bs-2026-27-c0058).',
    'As seen in bag-2025-26-c0042 and key-2024-25-c0012.',
  ];

  for (const raw of rawTexts) {
    const cleaned = cleanAnswerText(raw);
    assert.ok(!cleaned.includes('Chunk ID:'), `Chunk ID not removed: ${cleaned}`);
    assert.ok(!cleaned.includes('chunk_'), `chunk_ hash not removed: ${cleaned}`);
    assert.ok(!/bs-2026-27-c\d{4}/.test(cleaned), `Raw chunk ID pattern not removed: ${cleaned}`);
    assert.ok(!/bag-2025-26-c\d{4}/.test(cleaned), `Raw chunk ID pattern not removed: ${cleaned}`);
    assert.ok(!/key-2024-25-c\d{4}/.test(cleaned), `Raw chunk ID pattern not removed: ${cleaned}`);
  }
});

test('cleanAnswerText removes redundant Source: prefixes and citation trailers', () => {
  const text1 = 'Source: Budget at a Glance 2026-27 — Page 3.\nThe total expenditure is estimated at ₹53.5 lakh crore.';
  const cleaned1 = cleanAnswerText(text1);
  assert.ok(!cleaned1.toLowerCase().startsWith('source:'), 'Leading Source: line should be removed');
  assert.ok(cleaned1.includes('The total expenditure is estimated'), 'Answer content must be preserved');

  const text2 = 'Capital expenditure is ₹11 lakh crore.\n\n**Source:** Union Budget Speech 2025-26 — Page 12.';
  const cleaned2 = cleanAnswerText(text2);
  assert.ok(!cleaned2.includes('**Source:**'), 'Trailing Source citation line should be removed');
  assert.ok(cleaned2.includes('Capital expenditure is ₹11 lakh crore.'), 'Answer content preserved');
});

test('groupSources handles empty, null, and malformed inputs gracefully', () => {
  assert.deepEqual(groupSources([]), []);
  assert.deepEqual(groupSources(null), []);
  assert.deepEqual(groupSources(undefined), []);
  assert.deepEqual(groupSources([null, undefined]), []);
});

test('cleanAnswerText handles null, undefined, and non-string inputs safely without throwing', () => {
  assert.equal(cleanAnswerText(null), '');
  assert.equal(cleanAnswerText(undefined), '');
  assert.equal(cleanAnswerText(12345), '');
  assert.equal(cleanAnswerText({}), '');
});

test('groupSources preserves highest similarity score across multiple chunks of the same document', () => {
  const chunks = [
    {
      doc: 'Receipt Budget 2026-27',
      document_id: 'rec-2026-27',
      page_number: 10,
      similarity_score: 0.45,
    },
    {
      doc: 'Receipt Budget 2026-27',
      document_id: 'rec-2026-27',
      page_number: 12,
      similarity_score: 0.81,
    },
    {
      doc: 'Receipt Budget 2026-27',
      document_id: 'rec-2026-27',
      page_number: 14,
      similarity_score: 0.62,
    },
  ];

  const grouped = groupSources(chunks);
  assert.equal(grouped.length, 1);
  assert.equal(grouped[0].similarity_score, 0.81, 'Should preserve maximum similarity score');
  assert.deepEqual(grouped[0].pages, [10, 12, 14]);
  assert.equal(grouped[0].pagesLabel, 'Pages 10, 12, 14');
});

test('groupSources produces clean citationTitle when document has no page numbers', () => {
  const chunks = [
    {
      doc: 'General Budget Summary',
      document_id: 'gbs-overview',
      page: null,
      page_number: null,
      excerpt: 'Overview text without page.',
    },
  ];

  const grouped = groupSources(chunks);
  assert.equal(grouped.length, 1);
  assert.equal(grouped[0].pagesLabel, '');
  assert.equal(grouped[0].citationTitle, 'General Budget Summary');
});

test('cleanAnswerText preserves Indian Rupee currency symbols and financial numbers accurately', () => {
  const text = 'The outlay is ₹64,180 crore (bs-2021-22-c0018) representing 4.5% of GDP.';
  const cleaned = cleanAnswerText(text);
  assert.ok(cleaned.includes('₹64,180 crore'), 'Must preserve currency symbol and exact number');
  assert.ok(cleaned.includes('4.5% of GDP'), 'Must preserve percentage and GDP text');
  assert.ok(!cleaned.includes('bs-2021-22-c0018'), 'Must scrub chunk ID');
});

test('sanitizeUserError hides provider names, HTTP 429, and rate-limit details', () => {
  const hidden = [
    'Groq API rate limit 429 exceeded',
    'Gemini quota exhausted: retry in 30s',
    'OpenRouter too many requests',
  ];
  for (const raw of hidden) {
    const out = sanitizeUserError(raw);
    assert.ok(!/groq|gemini|openrouter|429|rate.?limit/i.test(out), `Leaked provider info: ${out}`);
    assert.ok(out.includes('temporarily busy'), `Expected neutral message, got: ${out}`);
  }
  assert.equal(sanitizeUserError('Please enter a budget question.'), 'Please enter a budget question.');
});
