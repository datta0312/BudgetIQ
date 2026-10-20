import { useState, useEffect, useMemo } from 'react';
import {
  Search,
  FileText,
  X,
  FileSearch,
  BookOpen,
  CalendarDays,
  ExternalLink,
  Download,
  CheckCircle2,
  AlertCircle,
  Clock,
  Layers,
} from 'lucide-react';
import { YEARS } from '../data/mockData.js';
import { API_BASE_URL } from '../utils/config.js';

const DOC_TYPE_LABELS = {
  budget_speech: 'Budget Speech',
  budget_at_a_glance: 'Budget at a Glance',
  key_to_budget: 'Key to Budget',
  finance_bill: 'Finance Bill',
  annual_financial_statement: 'Financial Statement',
  receipt_budget: 'Receipt Budget',
  expenditure_profile: 'Expenditure Profile',
};

export default function DocumentLibraryPage() {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState('');
  const [year, setYear] = useState('All Years');
  const [category, setCategory] = useState('All Categories');
  const [statusFilter, setStatusFilter] = useState('All Statuses');
  const [selected, setSelected] = useState(null);
  const [notice, setNotice] = useState(null);

  // Fetch actual document manifest from backend
  useEffect(() => {
    let active = true;
    const fetchDocuments = async () => {
      try {
        setLoading(true);
        setError(null);
        const res = await fetch(`${API_BASE_URL}/manifest`);
        if (!res.ok) {
          throw new Error(`Failed to fetch documents: HTTP ${res.status}`);
        }
        const data = await res.json();
        if (active) {
          const items = Array.isArray(data.items) ? data.items : [];
          setDocuments(items);
        }
      } catch (err) {
        if (active) {
          setError(err.message || 'Unable to connect to document repository');
        }
      } finally {
        if (active) setLoading(false);
      }
    };

    fetchDocuments();
    return () => {
      active = false;
    };
  }, []);

  const categories = useMemo(() => {
    const set = new Set();
    documents.forEach((d) => {
      const label = DOC_TYPE_LABELS[d.doc_type] || d.doc_type || 'Other';
      set.add(label);
    });
    return ['All Categories', ...Array.from(set).sort()];
  }, [documents]);

  const filtered = useMemo(() => {
    return documents.filter((doc) => {
      const catLabel = DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type || '';
      const textToSearch = [
        doc.title || '',
        doc.notes || '',
        doc.document_id || '',
        doc.financial_year || '',
        catLabel,
      ].join(' ').toLowerCase();

      const matchesQuery = !query || textToSearch.includes(query.toLowerCase());
      const matchesYear = year === 'All Years' || doc.financial_year === year;
      const matchesCategory = category === 'All Categories' || catLabel === category;
      const matchesStatus =
        statusFilter === 'All Statuses' ||
        (statusFilter === 'Downloaded' && doc.download_status === 'downloaded') ||
        (statusFilter === 'Pending' && doc.download_status !== 'downloaded');

      return matchesQuery && matchesYear && matchesCategory && matchesStatus;
    });
  }, [documents, query, year, category, statusFilter]);

  const openPdfInNewTab = (doc, e) => {
    if (e) e.stopPropagation();
    if (doc.download_status !== 'downloaded') {
      setNotice({
        type: 'warning',
        title: 'Original PDF Not Downloaded',
        message: `The official PDF for "${doc.title}" is listed in the manifest but has not been downloaded to the local server yet. Use the backend download API or inspect indiabudget.gov.in.`,
      });
      return;
    }
    const pdfUrl = `${API_BASE_URL}/documents/${doc.document_id}/pdf`;
    window.open(pdfUrl, '_blank', 'noopener,noreferrer');
  };

  const downloadedCount = useMemo(
    () => documents.filter((d) => d.download_status === 'downloaded').length,
    [documents]
  );

  return (
    <section className="page-scroll library-page">
      <div className="page-heading">
        <div>
          <div className="section-eyebrow">OFFICIAL KNOWLEDGE BASE</div>
          <h1>Union Budget Document Library</h1>
          <p>
            Official Indian Union Budget repository covering FY 2017–18 through FY 2026–27.
            Click any downloaded document to open the original PDF directly in your browser.
          </p>
        </div>
        <div className="demo-count">
          <FileText size={16} />
          <span>
            <strong>{downloadedCount}</strong> / {documents.length} PDFs Available
          </span>
        </div>
      </div>

      {notice && (
        <div
          style={{
            margin: '18px 0',
            padding: '12px 16px',
            background: 'rgba(231, 182, 109, 0.1)',
            border: '1px solid rgba(231, 182, 109, 0.25)',
            borderRadius: '10px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            color: '#e7b66d',
            fontSize: '11px',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '9px' }}>
            <AlertCircle size={17} />
            <span>
              <strong>{notice.title}:</strong> {notice.message}
            </span>
          </div>
          <button
            onClick={() => setNotice(null)}
            style={{
              background: 'transparent',
              border: 0,
              color: 'inherit',
              cursor: 'pointer',
              padding: '2px 6px',
            }}
            aria-label="Dismiss notice"
          >
            ✕
          </button>
        </div>
      )}

      {error && (
        <div
          style={{
            margin: '20px 0',
            padding: '14px 18px',
            background: 'rgba(239, 68, 68, 0.1)',
            border: '1px solid rgba(239, 68, 68, 0.25)',
            borderRadius: '10px',
            color: '#f87171',
            fontSize: '11px',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
          }}
        >
          <AlertCircle size={18} />
          <span>
            {error}. Ensure your FastAPI server is active on <code>{API_BASE_URL}</code>.
          </span>
        </div>
      )}

      <div className="filters-row">
        <label className="search-field">
          <Search size={16} />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search documents by title, keyword, or doc ID..."
            aria-label="Search documents"
          />
        </label>
        <label className="filter-select">
          <CalendarDays size={15} />
          <select
            value={year}
            onChange={(e) => setYear(e.target.value)}
            aria-label="Filter by financial year"
          >
            {YEARS.map((y) => (
              <option key={y} value={y}>
                {y === 'All Years' ? y : `FY ${y}`}
              </option>
            ))}
          </select>
        </label>
        <select
          className="plain-select"
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          aria-label="Filter by category"
        >
          {categories.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </div>

      {loading ? (
        <div className="empty-state">
          <Clock size={30} style={{ animation: 'spin 2s linear infinite' }} />
          <h3>Loading document repository...</h3>
          <p>Fetching official manifest records from BudgetIQ backend.</p>
        </div>
      ) : filtered.length === 0 ? (
        <div className="empty-state">
          <FileSearch size={32} />
          <h3>No matching budget documents found</h3>
          <p>Try searching for different keywords or reset your filters.</p>
          <button
            className="secondary-button"
            onClick={() => {
              setQuery('');
              setYear('All Years');
              setCategory('All Categories');
              setStatusFilter('All Statuses');
            }}
          >
            Reset all filters
          </button>
        </div>
      ) : (
        <div className="document-grid">
          {filtered.map((doc) => {
            const isDownloaded = doc.download_status === 'downloaded';
            const catLabel = DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type || 'Budget Doc';
            const pageCount = doc.total_pages ? `${doc.total_pages} pages` : 'PDF Document';

            return (
              <div
                className="document-card"
                key={doc.document_id}
                onClick={() => setSelected(doc)}
                style={{ cursor: 'pointer' }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelected(doc);
                  }
                }}
              >
                <div className="document-card-top">
                  <span className="file-icon">
                    <FileText size={19} />
                  </span>
                  <span
                    className="file-type"
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '4px',
                      color: isDownloaded ? 'var(--green, #5bd5a0)' : 'var(--muted)',
                      borderColor: isDownloaded ? 'rgba(91, 213, 160, 0.3)' : 'var(--border)',
                    }}
                  >
                    {isDownloaded ? (
                      <>
                        <CheckCircle2 size={11} /> Ready
                      </>
                    ) : (
                      <>
                        <Clock size={11} /> Pending
                      </>
                    )}
                  </span>
                </div>

                <span className="doc-year">FY {doc.financial_year}</span>
                <h3>{doc.title}</h3>
                <p>{doc.notes || `Official Indian Union Budget document for ${doc.financial_year}.`}</p>

                <div className="document-card-bottom">
                  <span>
                    {catLabel} · {pageCount}
                  </span>
                  {isDownloaded ? (
                    <button
                      onClick={(e) => openPdfInNewTab(doc, e)}
                      style={{
                        background: 'transparent',
                        border: 0,
                        color: 'var(--blue, #6b9bff)',
                        fontWeight: 600,
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '4px',
                        cursor: 'pointer',
                        padding: '4px 6px',
                        borderRadius: '6px',
                      }}
                      title="Open original PDF in new browser tab"
                      aria-label={`Open original PDF for ${doc.title}`}
                    >
                      Open PDF <ExternalLink size={12} />
                    </button>
                  ) : (
                    <span style={{ color: 'var(--muted-2)' }}>Details ↗</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div
            className="document-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="modal-title"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              className="modal-close"
              onClick={() => setSelected(null)}
              aria-label="Close details"
            >
              <X size={19} />
            </button>

            <div className="modal-icon">
              <BookOpen size={21} />
            </div>

            <span className="doc-year">FY {selected.financial_year}</span>
            <h2 id="modal-title">{selected.title}</h2>

            <div className="modal-meta">
              <span>
                Category{' '}
                <strong>
                  {DOC_TYPE_LABELS[selected.doc_type] || selected.doc_type || 'Document'}
                </strong>
              </span>
              <span>
                Status{' '}
                <strong
                  style={{
                    color:
                      selected.download_status === 'downloaded'
                        ? 'var(--green, #5bd5a0)'
                        : 'var(--amber, #e7b66d)',
                  }}
                >
                  {selected.download_status === 'downloaded' ? 'Downloaded' : 'Pending Download'}
                </strong>
              </span>
              <span>
                Pages <strong>{selected.total_pages || 'N/A'}</strong>
              </span>
            </div>

            <p>
              {selected.notes ||
                `Official Union Budget publication registered in the BudgetIQ manifest for ${selected.financial_year}.`}
            </p>

            <div
              style={{
                margin: '16px 0',
                padding: '12px',
                background: 'rgba(255, 255, 255, 0.025)',
                border: '1px solid var(--border)',
                borderRadius: '8px',
                display: 'grid',
                gap: '8px',
                fontSize: '10px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--muted)' }}>Document ID:</span>
                <code>{selected.document_id}</code>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--muted)' }}>Local Filename:</span>
                <code>{selected.local_filename || 'Not assigned'}</code>
              </div>
              {selected.total_chunks ? (
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--muted)' }}>Indexed Chunks:</span>
                  <span style={{ color: 'var(--blue)' }}>
                    <strong>{selected.total_chunks}</strong> vectors
                  </span>
                </div>
              ) : null}
            </div>

            {selected.download_status === 'downloaded' ? (
              <div style={{ display: 'flex', gap: '10px', marginTop: '16px' }}>
                <button
                  className="primary-button"
                  style={{
                    flex: 1,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '7px',
                  }}
                  onClick={() => openPdfInNewTab(selected)}
                >
                  <ExternalLink size={14} /> Open Original PDF in New Tab
                </button>
                <button
                  className="secondary-button"
                  onClick={() => setSelected(null)}
                >
                  Close
                </button>
              </div>
            ) : (
              <div>
                <div className="modal-note">
                  This official document is indexed in the manifest, but the PDF is not currently downloaded on the local server.
                  {selected.verified_url ? (
                    <div style={{ marginTop: '7px' }}>
                      Official Indian Union Budget archive URL:{' '}
                      <a
                        href={selected.verified_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{ color: 'var(--blue)', textDecoration: 'underline' }}
                      >
                        {selected.verified_url}
                      </a>
                    </div>
                  ) : null}
                </div>
                <button
                  className="secondary-button"
                  style={{ width: '100%', marginTop: '10px' }}
                  onClick={() => setSelected(null)}
                >
                  Close
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
