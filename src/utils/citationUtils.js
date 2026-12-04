/**
 * Utility functions for clean source citations and grouping in BudgetIQ.
 *
 * Implements strict removal of raw Chunk IDs and consolidates multiple chunks
 * from the same document into clear, sorted page ranges.
 */

/**
 * Group raw source chunks into consolidated document citations.
 *
 * Example input chunks:
 * - Union Budget Speech 2026-27, page 1, chunk `bs-2026-27-c0001`
 * - Union Budget Speech 2026-27, page 5, chunk `bs-2026-27-c0003`
 * - Union Budget Speech 2026-27, page 5, chunk `bs-2026-27-c0004`
 * - Key to Budget 2026-27, page 12, chunk `key-2026-27-c0012`
 *
 * Output:
 * - Group 1: Union Budget Speech 2026-27 — Pages 1, 5
 * - Group 2: Key to Budget 2026-27 — Page 12
 *
 * @param {Array} sources - Array of source chunk objects from backend.
 * @returns {Array} - Array of grouped citation objects without Chunk IDs.
 */
export function groupSources(sources) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return [];
  }

  const groupMap = new Map();

  for (const item of sources) {
    if (!item) continue;

    // Use stable document identifier if present, else fallback to doc title + year
    const stableKey = item.document_id || `${item.doc || 'Unknown'}::${item.year || ''}`;

    if (!groupMap.has(stableKey)) {
      groupMap.set(stableKey, {
        key: stableKey,
        document_id: item.document_id || null,
        doc: item.doc || 'Union Budget Document',
        year: item.year || null,
        doc_type: item.doc_type || null,
        pages: new Set(),
        excerpts: [],
        maxSimilarity: item.similarity_score != null ? item.similarity_score : null,
        maxCrossEncoderScore: item.cross_encoder_score != null ? item.cross_encoder_score : null,
      });
    }

    const group = groupMap.get(stableKey);

    // Extract page number safely from page_number (int) or page (string like "Page 5" or "Pages 22, 23")
    let pNum = null;
    if (typeof item.page_number === 'number' && !isNaN(item.page_number)) {
      pNum = item.page_number;
      group.pages.add(pNum);
    } else if (typeof item.page === 'number' && !isNaN(item.page)) {
      pNum = item.page;
      group.pages.add(pNum);
    } else if (typeof item.page === 'string') {
      const matches = Array.from(item.page.matchAll(/\b\d+\b/g));
      if (matches.length > 0) {
        for (const m of matches) {
          const val = parseInt(m[0], 10);
          if (!isNaN(val)) {
            group.pages.add(val);
            if (pNum === null) pNum = val;
          }
        }
      }
    }

    // Add unique excerpts for expanded details
    const cleanExcerpt = cleanAnswerText(item.excerpt || '').trim();
    if (cleanExcerpt && !group.excerpts.some((e) => e.text === cleanExcerpt)) {
      group.excerpts.push({
        page: pNum,
        text: cleanExcerpt,
      });
    }

    // Track highest similarity score
    if (item.similarity_score != null) {
      if (group.maxSimilarity == null || item.similarity_score > group.maxSimilarity) {
        group.maxSimilarity = item.similarity_score;
      }
    }

    // Track highest cross-encoder score
    if (item.cross_encoder_score != null) {
      if (group.maxCrossEncoderScore == null || item.cross_encoder_score > group.maxCrossEncoderScore) {
        group.maxCrossEncoderScore = item.cross_encoder_score;
      }
    }
  }

  // Format grouped sources with sorted, deduplicated page labels
  return Array.from(groupMap.values()).map((g) => {
    const sortedPages = Array.from(g.pages).sort((a, b) => a - b);

    let pagesLabel = '';
    if (sortedPages.length === 1) {
      pagesLabel = `Page ${sortedPages[0]}`;
    } else if (sortedPages.length > 1) {
      pagesLabel = `Pages ${sortedPages.join(', ')}`;
    }

    // E.g. "Union Budget Speech 2026-27 — Pages 1, 5" or "Union Budget Speech 2026-27"
    const citationTitle = pagesLabel ? `${g.doc} — ${pagesLabel}` : g.doc;

    return {
      key: g.key,
      document_id: g.document_id,
      doc: g.doc,
      year: g.year,
      doc_type: g.doc_type,
      pages: sortedPages,
      pagesLabel,
      citationTitle,
      excerpts: g.excerpts,
      similarity_score: g.maxSimilarity,
      cross_encoder_score: g.maxCrossEncoderScore,
    };
  });
}

/**
 * Remove internal Chunk IDs, chunk hashes, and redundant inline/standalone "Source: ..." 
 * citation blocks from user-facing text, allowing official source cards to display them cleanly.
 *
 * @param {string} text - Raw text string.
 * @returns {string} - Cleaned text suitable for chat display.
 */
export function cleanAnswerText(text) {
  if (!text || typeof text !== 'string') return '';
  return text
    // Remove internal chunk IDs (both prefixed and raw formats like bs-2026-27-c0001)
    .replace(/\(?\b[Cc]hunk\s*ID:\s*[a-zA-Z0-9_\-]+\)?/gi, '')
    .replace(/\bchunk_[a-zA-Z0-9_\-]+\b/gi, '')
    .replace(/\b(?:bs|bag|key|rec|fb|afs)-\d{4}-\d{2}-c\d{4}\b/gi, '')
    // Remove inline or leading "Source: Key to Budget ... — Page X." lines
    .replace(/(?:\*\*)?(?:Source|Sources):\s*(?:\*\*)?[A-Z0-9][a-zA-Z0-9\s—–\-,;]+(?:Page|Pages)\s*\d+[^.\n]*\.?/gi, '')
    // Remove standalone multiline/trailing "Source: ..." lines
    .replace(/(?:\r?\n|^)\s*(?:\*\*)?(?:Source|Sources):\s*(?:\*\*)?.*$/gim, '')
    // Clean leftover empty parentheses or excessive spaces
    .replace(/\(\s*\)/g, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

/**
 * Sanitize backend error strings so provider names, HTTP 429s, or technical
 * rate-limit messages are never shown to end users.
 *
 * @param {string} rawMessage
 * @returns {string}
 */
export function sanitizeUserError(rawMessage) {
  const msg = String(rawMessage || '').trim();
  if (!msg) return 'The answer service is temporarily busy. Please try again in a moment.';
  if (/(\b429\b|groq|gemini|openrouter|rate[\s-]?limit|too many requests|quota|retry in \d+|traceback|stack)/i.test(msg)) {
    return 'The answer service is temporarily busy. Please try again in a moment.';
  }
  return msg;
}
