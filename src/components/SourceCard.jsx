import { FileText, ChevronDown, CheckCircle2, ExternalLink, Zap } from 'lucide-react';
import { useState } from 'react';
import { API_BASE_URL } from '../utils/config.js';

export default function SourceCard({ source }) {
  const [expanded, setExpanded] = useState(false);

  const matchLabel =
    source.similarity_score != null
      ? ` · ${(source.similarity_score * 100).toFixed(0)}% match`
      : '';

  const hasCrossEncoderScore =
    source.cross_encoder_score != null && source.cross_encoder_score !== undefined;

  const hasPdf = Boolean(source.document_id);
  const pdfUrl = hasPdf ? `${API_BASE_URL}/documents/${source.document_id}/pdf` : null;

  const openPdf = (e) => {
    e.stopPropagation();
    if (pdfUrl) {
      window.open(pdfUrl, '_blank', 'noopener,noreferrer');
    }
  };

  return (
    <div className={`source-card ${expanded ? 'is-expanded' : ''}`}>
      <button
        className="source-main"
        onClick={() => setExpanded(!expanded)}
        aria-expanded={expanded}
        aria-label={`Toggle excerpts for ${source.doc}`}
        type="button"
      >
        <span className="source-icon">
          <FileText size={15} />
        </span>

        <span className="source-info">
          <strong className="source-title">
            {source.citationTitle || source.doc}
          </strong>
          <small className="source-meta">
            {source.year ? `FY ${source.year}` : ''}
            {source.pagesLabel ? ` · ${source.pagesLabel}` : ''}
            {matchLabel}
            {hasCrossEncoderScore && (
              <span className="ce-score-badge" title="Cross-Encoder relevance score">
                <Zap size={9} />
                {source.cross_encoder_score.toFixed(2)}
              </span>
            )}
          </small>
        </span>

        <div className="source-actions" onClick={(e) => e.stopPropagation()}>
          {hasPdf && (
            <button
              className="source-pdf-btn"
              onClick={openPdf}
              title={`Open original PDF for ${source.doc}`}
              aria-label={`Open original PDF for ${source.doc}`}
              type="button"
            >
              <span>Open PDF</span>
              <ExternalLink size={12} />
            </button>
          )}
          <span className={`source-chevron ${expanded ? 'rotated' : ''}`}>
            <ChevronDown size={15} />
          </span>
        </div>
      </button>

      <div className={`source-accordion ${expanded ? 'expanded' : ''}`}>
        <div className="source-accordion-inner">
          <div className="source-excerpt">
            {Array.isArray(source.excerpts) && source.excerpts.length > 0 ? (
              source.excerpts.map((item, idx) => (
                <div key={idx} className="excerpt-item">
                  {item.page != null && (
                    <div className="excerpt-page-badge">
                      <span>Page {item.page}</span>
                    </div>
                  )}
                  <p className="excerpt-text">{item.text || item}</p>
                </div>
              ))
            ) : (
              <p className="excerpt-text">Official budget document excerpt.</p>
            )}

            <div className="source-footer-meta">
              <span className="official-badge">
                <CheckCircle2 size={12} /> Official Budget Document
                {source.pagesLabel ? ` (${source.pagesLabel})` : ''}
              </span>
              {hasPdf && (
                <a
                  href={pdfUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="source-view-link"
                  onClick={(e) => e.stopPropagation()}
                >
                  View original PDF in new tab <ExternalLink size={11} />
                </a>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
