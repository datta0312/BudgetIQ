import { useState } from 'react';
import {
  Settings2,
  Eye,
  CalendarDays,
  Moon,
  Sun,
  Info,
  Check,
  Cpu,
  Database,
  Layers,
  FileText,
  Server,
  Zap,
} from 'lucide-react';
import { YEARS } from '../data/mockData.js';

export default function SettingsPage({
  sourcesVisible,
  setSourcesVisible,
  defaultYear,
  setDefaultYear,
  theme,
  setTheme,
}) {
  const [saved, setSaved] = useState(false);

  const handleThemeChange = (newTheme) => {
    setTheme(newTheme);
    setSaved(false);
  };

  const handleSave = () => {
    try {
      localStorage.setItem(
        'budgetiq_settings',
        JSON.stringify({
          sourcesVisible,
          defaultYear,
          theme,
        })
      );
      localStorage.setItem('budgetiq_theme', theme);
      setSaved(true);
    } catch {
      setSaved(false);
    }
  };

  return (
    <section className="page-scroll settings-page">
      <div className="page-heading">
        <div>
          <div className="section-eyebrow">PREFERENCES & ARCHITECTURE</div>
          <h1>Settings</h1>
          <p>Manage interface preferences, default query years, and explore system architecture.</p>
        </div>
        <div className="settings-symbol">
          <Settings2 size={20} />
        </div>
      </div>

      <div className="settings-stack">
        {/* Theme Selector */}
        <div className="settings-card">
          <div className="settings-icon">
            {theme === 'light' ? <Sun size={18} /> : <Moon size={18} />}
          </div>
          <div className="settings-copy">
            <h3>Interface theme</h3>
            <p>Select your preferred color mode across the entire application.</p>
          </div>
          <select
            className="plain-select settings-select"
            value={theme || 'dark'}
            onChange={(e) => handleThemeChange(e.target.value)}
            aria-label="Select interface theme"
          >
            <option value="dark">Dark navy (Default)</option>
            <option value="light">Clean light</option>
          </select>
        </div>

        {/* Source Cards Visibility */}
        <div className="settings-card">
          <div className="settings-icon">
            <Eye size={18} />
          </div>
          <div className="settings-copy">
            <h3>Show source cards by default</h3>
            <p>Display expandable RAG source citations with page numbers below assistant answers.</p>
          </div>
          <label className="switch" aria-label="Toggle source cards visibility">
            <input
              type="checkbox"
              checked={sourcesVisible}
              onChange={(e) => {
                setSourcesVisible(e.target.checked);
                setSaved(false);
              }}
            />
            <span />
          </label>
        </div>

        {/* Default Financial Year */}
        <div className="settings-card">
          <div className="settings-icon">
            <CalendarDays size={18} />
          </div>
          <div className="settings-copy">
            <h3>Default financial year</h3>
            <p>Initial year filter applied when starting new chat conversations.</p>
          </div>
          <select
            className="plain-select settings-select"
            value={defaultYear}
            onChange={(e) => {
              setDefaultYear(e.target.value);
              setSaved(false);
            }}
            aria-label="Select default financial year"
          >
            {YEARS.map((y) => (
              <option key={y} value={y}>
                {y === 'All Years' ? y : `FY ${y}`}
              </option>
            ))}
          </select>
        </div>

        {/* Save Row */}
        <div className="settings-save-row">
          <span>
            {saved && (
              <>
                <Check size={15} /> Preferences saved locally
              </>
            )}
          </span>
          <button className="primary-button" onClick={handleSave}>
            Save preferences
          </button>
        </div>

        {/* About BudgetIQ & Architecture Section */}
        <div className="settings-about">
          <div className="about-title">
            <Info size={17} />
            <span>About BudgetIQ — Operational Architecture</span>
          </div>

          <p>
            BudgetIQ is a specialized Retrieval-Augmented Generation (RAG) assistant designed for
            researching official Indian Union Budget publications. It provides grounded, factual answers
            derived directly from official Government of India budget documents (covering FY 2017–18 through FY 2026–27).
          </p>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: '10px',
              margin: '16px 0',
            }}
          >
            <div
              style={{
                padding: '12px',
                borderRadius: '8px',
                background: 'rgba(255, 255, 255, 0.03)',
                border: '1px solid var(--border)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '7px', color: 'var(--blue)', fontWeight: 600, fontSize: '11px', marginBottom: '4px' }}>
                <Server size={14} /> Frontend & Backend
              </div>
              <div style={{ fontSize: '10px', color: 'var(--muted)', lineHeight: 1.5 }}>
                React 18 + Vite frontend paired with a FastAPI asynchronous backend server.
              </div>
            </div>

            <div
              style={{
                padding: '12px',
                borderRadius: '8px',
                background: 'rgba(255, 255, 255, 0.03)',
                border: '1px solid var(--border)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '7px', color: 'var(--violet)', fontWeight: 600, fontSize: '11px', marginBottom: '4px' }}>
                <FileText size={14} /> Official PDF Processing
              </div>
              <div style={{ fontSize: '10px', color: 'var(--muted)', lineHeight: 1.5 }}>
                Automated PyMuPDF page-by-page text extraction with table and layout preservation.
              </div>
            </div>

            <div
              style={{
                padding: '12px',
                borderRadius: '8px',
                background: 'rgba(255, 255, 255, 0.03)',
                border: '1px solid var(--border)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '7px', color: 'var(--green)', fontWeight: 600, fontSize: '11px', marginBottom: '4px' }}>
                <Database size={14} /> ChromaDB Vector Database
              </div>
              <div style={{ fontSize: '10px', color: 'var(--muted)', lineHeight: 1.5 }}>
                <code>all-MiniLM-L6-v2</code> embeddings (384-dim) indexing 2,600+ chunks in <code>budgetiq_chunks</code>.
              </div>
            </div>

            <div
              style={{
                padding: '12px',
                borderRadius: '8px',
                background: 'rgba(255, 255, 255, 0.03)',
                border: '1px solid var(--border)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '7px', color: 'var(--amber)', fontWeight: 600, fontSize: '11px', marginBottom: '4px' }}>
                <Zap size={14} /> Groq RAG LLM Generation
              </div>
              <div style={{ fontSize: '10px', color: 'var(--muted)', lineHeight: 1.5 }}>
                Ultra-fast answer generation strictly grounded in retrieved official excerpts.
              </div>
            </div>
          </div>

          <div className="phase-status">
            <span>Verified Operational Capabilities</span>
            <strong>Live RAG Pipeline · Official Documents & Citations</strong>
          </div>

          <div className="roadmap" style={{ marginTop: '14px' }}>
            <span>
              <i className="complete" /> Official Multi-Year Budget Document Collection &amp; Manifest (2017–18 to 2026–27)
            </span>
            <span>
              <i className="complete" /> Verified Text Extraction with PyMuPDF &amp; Metadata Tracking
            </span>
            <span>
              <i className="complete" /> Overlapping Structural Text Chunking Engine (~800 characters)
            </span>
            <span>
              <i className="complete" /> Persistent ChromaDB Vector Store &amp; Semantic Similarity Retrieval
            </span>
            <span>
              <i className="complete" /> Groq API Integration with Strict Factual System Prompts
            </span>
            <span>
              <i className="complete" /> Interactive Document Library with Direct Browser PDF Streaming
            </span>
            <span>
              <i className="complete" /> Full Dark and Light Theme Support with Markdown Chat Formatting
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
