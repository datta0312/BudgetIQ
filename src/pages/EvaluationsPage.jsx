import { useState, useEffect, useMemo } from 'react';
import {
  Activity,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Play,
  Clock,
  Search,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  FileText,
  ShieldCheck,
  Target,
  Sparkles,
  Info,
  Calendar,
  Layers,
  Zap,
  ToggleLeft,
  ToggleRight,
  Database,
} from 'lucide-react';
import { API_BASE_URL } from '../utils/config.js';

export default function EvaluationsPage() {
  const [runs, setRuns] = useState([]);
  const [activeRun, setActiveRun] = useState(null);
  const [loading, setLoading] = useState(false);
  const [fetchingHistory, setFetchingHistory] = useState(true);
  const [error, setError] = useState(null);

  // Filters
  const [statusFilter, setStatusFilter] = useState('ALL'); // ALL, PASSED, FAILED
  const [typeFilter, setTypeFilter] = useState('ALL');     // ALL, factual, expenditure, comparison, insufficient_information
  const [searchQuery, setSearchQuery] = useState('');
  const [expandedId, setExpandedId] = useState(null);

  // Run config
  const [mockMode, setMockMode] = useState(false);
  const [useLlmEvaluator, setUseLlmEvaluator] = useState(false);
  const [activeTab, setActiveTab] = useState('summary'); // 'summary' or 'cases'

  // Reranking status
  const [rerankingStatus, setRerankingStatus] = useState(null);
  // Cache status
  const [cacheStatus, setCacheStatus] = useState(null);

  // Fetch reranking status from backend
  const fetchRerankingStatus = async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/reranking/status`);
      if (res.ok) {
        const data = await res.json();
        setRerankingStatus(data);
      }
    } catch (err) {
      console.warn('Could not fetch reranking status:', err);
    }
  };

  // Fetch cache status from backend
  const fetchCacheStatus = async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/cache/status`);
      if (res.ok) {
        const data = await res.json();
        setCacheStatus(data);
      }
    } catch (err) {
      console.warn('Could not fetch cache status:', err);
    }
  };

  // Fetch past runs on mount
  const fetchRuns = async () => {
    try {
      setFetchingHistory(true);
      const res = await fetch(`${API_BASE_URL}/evaluations/results?limit=10`);
      if (res.ok) {
        const data = await res.json();
        const list = data.runs || [];
        setRuns(list);
        if (list.length > 0 && !activeRun) {
          // Load full report for latest run
          fetchRunDetail(list[0].run_id);
        }
      }
    } catch (err) {
      console.warn('Failed to fetch evaluation runs:', err);
    } finally {
      setFetchingHistory(false);
    }
  };

  const fetchRunDetail = async (runId) => {
    try {
      const res = await fetch(`${API_BASE_URL}/evaluations/results/${runId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveRun(data);
      }
    } catch (err) {
      console.warn(`Failed to fetch run ${runId}:`, err);
    }
  };

  useEffect(() => {
    fetchRuns();
    fetchRerankingStatus();
    fetchCacheStatus();
  }, []);

  // Trigger evaluation run
  const triggerRun = async (sampleSize) => {
    try {
      setLoading(true);
      setError(null);
      const payload = {
        sample_size: sampleSize,
        mock_chat_generation: mockMode,
        use_llm_evaluator: useLlmEvaluator,
        pass_threshold: 0.65,
      };

      const res = await fetch(`${API_BASE_URL}/evaluations/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server returned error (${res.status})`);
      }

      const report = await res.json();
      setActiveRun(report);
      // Refresh historical list
      await fetchRuns();
    } catch (err) {
      setError(err.message || 'Evaluation run failed. Please verify backend is running.');
    } finally {
      setLoading(false);
    }
  };

  // Filter test results
  const testCases = activeRun?.test_results || [];
  const filteredCases = useMemo(() => {
    return testCases.filter((tc) => {
      if (statusFilter === 'PASSED' && !tc.passed) return false;
      if (statusFilter === 'FAILED' && tc.passed) return false;
      if (typeFilter !== 'ALL' && tc.question_type !== typeFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchesQ = tc.question?.toLowerCase().includes(q);
        const matchesId = tc.test_id?.toLowerCase().includes(q);
        const matchesAns = tc.generated_answer?.toLowerCase().includes(q);
        if (!matchesQ && !matchesId && !matchesAns) return false;
      }
      return true;
    });
  }, [testCases, statusFilter, typeFilter, searchQuery]);

  const summary = activeRun?.summary || {};
  const passRate = activeRun?.pass_rate_percentage ?? 0.0;
  const totalEvaluated = activeRun?.total_evaluated ?? 0;
  const passedCount = activeRun?.passed_count ?? 0;
  const failedCount = activeRun?.failed_count ?? 0;

  const scoreBadgeColor = (val, target = 0.70) => {
    if (val === null || val === undefined) return 'score-na';
    if (val >= target) return 'score-good';
    if (val >= target - 0.15) return 'score-warn';
    return 'score-bad';
  };

  return (
    <div className="eval-container">
      {/* Header bar */}
      <div className="eval-header">
        <div>
          <div className="eval-badge">
            <ShieldCheck size={14} /> AI Quality & Reliability Evaluations
          </div>
          <h1 className="eval-title">BudgetIQ RAG Benchmark Evaluator</h1>
          <p className="eval-subtitle">
            Evaluating the Indian Union Budget Assistant against 5 core RAG metrics (Faithfulness, Relevancy, Precision, Recall, Correctness).
          </p>
        </div>

        <div className="eval-actions">
          <label className="mock-toggle" title="Run fast simulated evaluation without consuming Groq API quota">
            <input
              type="checkbox"
              checked={mockMode}
              onChange={(e) => setMockMode(e.target.checked)}
            />
            <span>Mock Mode (Simulation)</span>
          </label>

          <label className="mock-toggle" title="Use Groq LLM as judge for claim-level verification">
            <input
              type="checkbox"
              checked={useLlmEvaluator}
              onChange={(e) => setUseLlmEvaluator(e.target.checked)}
            />
            <span>LLM Evaluator (Groq Judge)</span>
          </label>

          <button
            className="secondary-button"
            disabled={loading}
            onClick={() => triggerRun(5)}
            title="Evaluate 5 representative questions for quick check"
          >
            {loading ? <RefreshCw className="spin" size={15} /> : <Play size={15} />}
            <span>Quick Check (5 Tests)</span>
          </button>

          <button
            className="primary-button"
            disabled={loading}
            onClick={() => triggerRun(null)}
            title="Run full benchmark across all 35 Union Budget test cases"
          >
            {loading ? <RefreshCw className="spin" size={15} /> : <Sparkles size={15} />}
            <span>Run Full Benchmark (35 Tests)</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="eval-error-banner">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Optimization Status Panels */}
      <div className="optimization-panels-row">
        {rerankingStatus && (
          <div className="reranking-status-panel">
            <div className="reranking-status-header">
              <Zap size={15} />
              <span>Cross-Encoder Reranking</span>
              <span className={`reranking-badge ${rerankingStatus.reranking_enabled ? 'badge-enabled' : 'badge-disabled'}`}>
                {rerankingStatus.reranking_enabled ? 'ENABLED' : 'DISABLED'}
              </span>
            </div>
            <div className="reranking-status-grid">
              <div className="reranking-stat">
                <span className="rr-label">Model</span>
                <span className="rr-value" title={rerankingStatus.model_name}>
                  {rerankingStatus.model_name?.split('/').pop() || '—'}
                </span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Model Ready</span>
                <span className={`rr-value ${rerankingStatus.model_loaded ? 'rr-ok' : 'rr-warn'}`}>
                  {rerankingStatus.model_loaded ? '✓ Loaded' : '⚠ Not Loaded'}
                </span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Initial Retrieval</span>
                <span className="rr-value">{rerankingStatus.initial_retrieval_k} chunks</span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Final Context</span>
                <span className="rr-value">{rerankingStatus.final_context_k} chunks</span>
              </div>
            </div>
            {rerankingStatus.load_error && (
              <div className="reranking-error-note">
                <AlertTriangle size={13} /> {rerankingStatus.load_error}
              </div>
            )}
          </div>
        )}

        {cacheStatus && (
          <div className="reranking-status-panel cache-status-panel">
            <div className="reranking-status-header">
              <Database size={15} />
              <span>Response Cache</span>
              <span className={`reranking-badge ${cacheStatus.cache_enabled ? 'badge-enabled' : 'badge-disabled'}`}>
                {cacheStatus.cache_enabled ? 'ENABLED' : 'DISABLED'}
              </span>
            </div>
            <div className="reranking-status-grid">
              <div className="reranking-stat">
                <span className="rr-label">Backend</span>
                <span className="rr-value">
                  {cacheStatus.backend_type === 'redis' ? 'Redis' : 'In-Memory (TTL)'}
                </span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Status</span>
                <span className={`rr-value ${cacheStatus.backend_connected ? 'rr-ok' : 'rr-warn'}`}>
                  {cacheStatus.backend_connected ? '✓ Active' : '⚠ Degraded'}
                </span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Hit Rate</span>
                <span className="rr-value">
                  {cacheStatus.hit_rate_percentage}% ({cacheStatus.hits}/{cacheStatus.total_requests})
                </span>
              </div>
              <div className="reranking-stat">
                <span className="rr-label">Cached Entries</span>
                <span className="rr-value">{cacheStatus.entry_count} (TTL {cacheStatus.default_ttl_seconds}s)</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {loading && (
        <div className="eval-loading-state">
          <div className="pulse-spinner" />
          <h3>Executing AI Evaluation Pipeline...</h3>
          <p>
            Passing benchmark queries through ChromaDB retrieval and Groq LLM inference, then computing mathematical semantic grounding.
          </p>
        </div>
      )}

      {/* Top Mode Banner */}
      {activeRun && !loading && (
        <div className={`eval-mode-banner ${activeRun.evaluation_mode === 'MOCK' || activeRun.is_simulated ? 'banner-mock' : 'banner-real'}`}>
          {activeRun.evaluation_mode === 'MOCK' || activeRun.is_simulated ? (
            <>
              <AlertTriangle size={20} className="banner-icon-mock" />
              <div>
                <div className="banner-title">SIMULATED / MOCK RUN ({activeRun.run_id})</div>
                <div className="banner-desc">
                  This evaluation was executed in mock simulation mode for fast UI/pipeline testing. Results are synthetic and do not consume Groq API quota.
                </div>
              </div>
            </>
          ) : (
            <>
              <ShieldCheck size={20} className="banner-icon-real" />
              <div>
                <div className="banner-title">GENUINE AI BENCHMARK ({activeRun.run_id})</div>
                <div className="banner-desc">
                  Evaluated against live ChromaDB vector search chunks and Groq LLM inference, strictly scored against verified Union Budget reference ground truth.
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Top Summary Cards */}
      {activeRun && !loading && (
        <>
          <div className="eval-metrics-grid">
            {/* Overall Pass Card */}
            <div className="metric-card highlight-card">
              <div className="metric-header">
                <span className="metric-label">Benchmark Status</span>
                <span className={`status-pill ${activeRun.evaluation_mode === 'MOCK' || activeRun.is_simulated ? 'pill-mock' : (passRate >= 75 ? 'pill-good' : 'pill-warn')}`}>
                  {activeRun.evaluation_mode === 'MOCK' || activeRun.is_simulated ? 'MOCK' : (passRate >= 75 ? 'PASSED' : 'ATTENTION')}
                </span>
              </div>
              <div className="metric-big-value">{passRate}%</div>
              <div className="metric-meta">
                <span>{passedCount} Passed</span> · <span>{failedCount} Failed</span> · <span>{totalEvaluated} Total</span>
              </div>
              <div className="metric-meta" style={{ marginTop: '4px', fontSize: '11px', color: 'var(--muted)' }}>
                <span>Executions: {activeRun.successful_executions ?? totalEvaluated} Success</span>
                {(activeRun.execution_errors ?? 0) > 0 && (
                  <span style={{ color: '#ef4444', fontWeight: 600 }}> · {activeRun.execution_errors} Errors</span>
                )}
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.min(100, passRate)}%` }} />
              </div>
            </div>

            {/* 1. Faithfulness */}
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">1. Faithfulness</span>
                <span className={`score-chip ${scoreBadgeColor(summary.faithfulness, 0.70)}`}>
                  {summary.faithfulness !== null && summary.faithfulness !== undefined ? `${Math.round(summary.faithfulness * 100)}%` : 'N/A'}
                </span>
              </div>
              <div className="metric-score-bar">
                <div
                  className="bar-fill"
                  style={{ width: `${(summary.faithfulness || 0) * 100}%` }}
                />
              </div>
              <p className="metric-desc">
                Measures whether generated claims are supported by retrieved documents without hallucinations.
              </p>
              <div className="metric-target">Target: ≥ 70%</div>
            </div>

            {/* 2. Answer Relevancy */}
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">2. Answer Relevancy</span>
                <span className={`score-chip ${scoreBadgeColor(summary.answer_relevancy, 0.70)}`}>
                  {summary.answer_relevancy !== null && summary.answer_relevancy !== undefined ? `${Math.round(summary.answer_relevancy * 100)}%` : 'N/A'}
                </span>
              </div>
              <div className="metric-score-bar">
                <div
                  className="bar-fill"
                  style={{ width: `${(summary.answer_relevancy || 0) * 100}%` }}
                />
              </div>
              <p className="metric-desc">
                Measures how directly and completely the answer addresses the specific budget query.
              </p>
              <div className="metric-target">Target: ≥ 70%</div>
            </div>

            {/* 3. Context Precision */}
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">3. Context Precision</span>
                <span className={`score-chip ${scoreBadgeColor(summary.context_precision, 0.60)}`}>
                  {summary.context_precision !== null && summary.context_precision !== undefined ? `${Math.round(summary.context_precision * 100)}%` : 'N/A'}
                </span>
              </div>
              <div className="metric-score-bar">
                <div
                  className="bar-fill"
                  style={{ width: `${(summary.context_precision || 0) * 100}%` }}
                />
              </div>
              <p className="metric-desc">
                Evaluates ranking quality: checks whether relevant chunks appear at top retrieval ranks (MAP).
              </p>
              <div className="metric-target">Target: ≥ 60%</div>
            </div>

            {/* 4. Context Recall */}
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">4. Context Recall</span>
                <span className={`score-chip ${scoreBadgeColor(summary.context_recall, 0.60)}`}>
                  {summary.context_recall !== null && summary.context_recall !== undefined ? `${Math.round(summary.context_recall * 100)}%` : 'N/A'}
                </span>
              </div>
              <div className="metric-score-bar">
                <div
                  className="bar-fill"
                  style={{ width: `${(summary.context_recall || 0) * 100}%` }}
                />
              </div>
              <p className="metric-desc">
                Measures whether the retrieved context contains all required facts from ground-truth references.
              </p>
              <div className="metric-target">Target: ≥ 60%</div>
            </div>

            {/* 5. Answer Correctness */}
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">5. Answer Correctness</span>
                <span className={`score-chip ${scoreBadgeColor(summary.answer_correctness, 0.70)}`}>
                  {summary.answer_correctness !== null && summary.answer_correctness !== undefined ? `${Math.round(summary.answer_correctness * 100)}%` : 'N/A'}
                </span>
              </div>
              <div className="metric-score-bar">
                <div
                  className="bar-fill"
                  style={{ width: `${(summary.answer_correctness || 0) * 100}%` }}
                />
              </div>
              <p className="metric-desc">
                Semantic and factual agreement between generated answer and official reference truth.
              </p>
              <div className="metric-target">Target: ≥ 70%</div>
            </div>
          </div>

          {/* Previous Runs Selector */}
          {runs.length > 1 && (
            <div className="runs-history-bar">
              <span className="history-label"><Clock size={14} /> Evaluation Run History:</span>
              <div className="history-pills">
                {runs.map((r) => {
                  const isMock = r.evaluation_mode === 'MOCK' || r.is_simulated;
                  return (
                    <button
                      key={r.run_id}
                      className={`history-pill ${r.run_id === activeRun?.run_id ? 'active' : ''} ${isMock ? 'pill-mock' : 'pill-real'}`}
                      onClick={() => fetchRunDetail(r.run_id)}
                      title={`Run ${r.run_id} (${isMock ? 'SIMULATED MOCK' : 'REAL BENCHMARK'})`}
                    >
                      <span className="mode-pill-tag">{isMock ? 'MOCK' : 'REAL'}</span>
                      <span>{r.run_id.replace('run_', '')}</span>
                      <span className="pill-rate">{r.pass_rate_percentage}%</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Test Cases Header & Filters */}
          <div className="eval-table-header">
            <div className="table-title-row">
              <h2>Individual Test Case Results ({filteredCases.length} of {totalEvaluated})</h2>
              <div className="run-meta-tag">
                Run ID: <code>{activeRun.run_id}</code> · Duration: {activeRun.total_duration_seconds}s
              </div>
            </div>

            <div className="eval-filter-row">
              <div className="search-field" style={{ flex: '1 1 260px' }}>
                <Search size={15} />
                <input
                  type="text"
                  placeholder="Filter by question, ID, or keywords..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                />
              </div>

              <select
                className="plain-select"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
              >
                <option value="ALL">All Statuses ({totalEvaluated})</option>
                <option value="PASSED">Passed Only ({passedCount})</option>
                <option value="FAILED">Failed Only ({failedCount})</option>
              </select>

              <select
                className="plain-select"
                value={typeFilter}
                onChange={(e) => setTypeFilter(e.target.value)}
              >
                <option value="ALL">All Question Types</option>
                <option value="factual">Factual Queries</option>
                <option value="expenditure">Expenditure & Amounts</option>
                <option value="comparison">Comparisons</option>
                <option value="insufficient_information">Insufficient Info / Out-of-Scope</option>
              </select>
            </div>
          </div>

          {/* Test Cases Accordion List */}
          <div className="test-cases-list">
            {filteredCases.map((tc) => {
              const isExpanded = expandedId === tc.test_id;
              return (
                <div
                  key={tc.test_id}
                  className={`test-case-card ${tc.passed ? 'tc-passed' : 'tc-failed'} ${isExpanded ? 'expanded' : ''}`}
                >
                  <div
                    className="tc-summary-row"
                    onClick={() => setExpandedId(isExpanded ? null : tc.test_id)}
                  >
                    <div className="tc-status-icon">
                      {tc.passed ? (
                        <CheckCircle2 size={18} className="icon-pass" />
                      ) : (
                        <XCircle size={18} className="icon-fail" />
                      )}
                    </div>

                    <div className="tc-main-info">
                      <div className="tc-tags">
                        <span className="tc-id-tag">{tc.test_id}</span>
                        {tc.execution_status === 'error' && (
                          <span className="tc-error-badge">Execution Error</span>
                        )}
                        {tc.financial_year && (
                          <span className="tc-year-tag">FY {tc.financial_year}</span>
                        )}
                        <span className="tc-type-tag">{tc.question_type}</span>
                        {!tc.is_sufficient && (
                          <span className="tc-out-scope-tag">Out-of-Scope</span>
                        )}
                      </div>
                      <div className="tc-question">{tc.question}</div>
                    </div>

                    <div className="tc-metric-scores">
                      <div className="score-mini" title="Faithfulness">
                        <span className="lbl">Faith</span>
                        <span className={`val ${scoreBadgeColor(tc.faithfulness?.score, 0.70)}`}>
                          {tc.faithfulness?.score !== null && tc.faithfulness?.score !== undefined ? `${Math.round(tc.faithfulness.score * 100)}%` : '-'}
                        </span>
                      </div>
                      <div className="score-mini" title="Relevancy">
                        <span className="lbl">Relev</span>
                        <span className={`val ${scoreBadgeColor(tc.answer_relevancy?.score, 0.70)}`}>
                          {tc.answer_relevancy?.score !== null && tc.answer_relevancy?.score !== undefined ? `${Math.round(tc.answer_relevancy.score * 100)}%` : '-'}
                        </span>
                      </div>
                      <div className="score-mini" title="Precision">
                        <span className="lbl">Prec</span>
                        <span className={`val ${scoreBadgeColor(tc.context_precision?.score, 0.60)}`}>
                          {tc.context_precision?.score !== null && tc.context_precision?.score !== undefined ? `${Math.round(tc.context_precision.score * 100)}%` : '-'}
                        </span>
                      </div>
                      <div className="score-mini" title="Recall">
                        <span className="lbl">Recall</span>
                        <span className={`val ${scoreBadgeColor(tc.context_recall?.score, 0.60)}`}>
                          {tc.context_recall?.score !== null && tc.context_recall?.score !== undefined ? `${Math.round(tc.context_recall.score * 100)}%` : '-'}
                        </span>
                      </div>
                      <div className="score-mini" title="Correctness">
                        <span className="lbl">Correct</span>
                        <span className={`val ${scoreBadgeColor(tc.answer_correctness?.score, 0.70)}`}>
                          {tc.answer_correctness?.score !== null && tc.answer_correctness?.score !== undefined ? `${Math.round(tc.answer_correctness.score * 100)}%` : '-'}
                        </span>
                      </div>
                    </div>

                    <button className="expand-chevron" aria-label="Toggle details">
                      {isExpanded ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
                    </button>
                  </div>

                  {/* Expanded Details */}
                  {isExpanded && (
                    <div className="tc-expanded-details">
                      {tc.execution_status === 'error' && (
                        <div className="tc-exec-error-box">
                          <strong>⚠️ RAG Execution Failed:</strong> {tc.error_message || 'Pipeline execution failed'}
                        </div>
                      )}

                      {tc.failure_reasons && tc.failure_reasons.length > 0 && (
                        <div className="failure-box">
                          <strong>Failure Diagnostics:</strong>
                          <ul>
                            {tc.failure_reasons.map((r, i) => (
                              <li key={i}>{r}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <div className="answers-comparison-grid">
                        <div className="answer-column">
                          <h4>Generated RAG Answer</h4>
                          <div className="answer-text generated-box">
                            {tc.generated_answer || 'No answer generated.'}
                          </div>
                        </div>

                        <div className="answer-column">
                          <h4>Official Reference Answer (Ground Truth)</h4>
                          <div className="answer-text reference-box">
                            {tc.reference_answer}
                          </div>
                        </div>
                      </div>

                      {/* Retrieved sources metadata */}
                      <div className="tc-sources-section">
                        <h4>Retrieved Context Chunks ({tc.retrieved_sources?.length || 0})</h4>
                        {tc.retrieved_sources && tc.retrieved_sources.length > 0 ? (
                          <div className="sources-list">
                            {tc.retrieved_sources.map((src, i) => (
                              <div key={i} className="source-mini-card">
                                <div className="source-meta-row">
                                  <strong>{src.doc || 'Budget Document'}</strong>
                                  <span>{src.year ? `FY ${src.year}` : ''}</span>
                                  <span>{src.page || ''}</span>
                                  {src.similarity_score && (
                                    <span className="sim-score">Sim: {Math.round(src.similarity_score * 100)}%</span>
                                  )}
                                </div>
                                <p className="source-excerpt">{src.excerpt}</p>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="empty-subtext">No chunks retrieved for this test case (as expected for out-of-scope queries).</p>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* Empty State when no runs exist */}
      {!activeRun && !loading && !fetchingHistory && (
        <div className="empty-state">
          <Activity size={36} />
          <h3>No AI Evaluations Run Yet</h3>
          <p>
            Click &quot;Quick Check (5 Tests)&quot; or &quot;Run Full Benchmark (35 Tests)&quot; above to evaluate the BudgetIQ RAG chatbot against official Indian Union Budget ground truth.
          </p>
        </div>
      )}
    </div>
  );
}

