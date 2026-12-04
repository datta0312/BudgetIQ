import { useEffect, useMemo, useState, useCallback, useRef } from 'react';
import { Menu, Eye, MessageSquareText } from 'lucide-react';
import Sidebar from './components/Sidebar.jsx';
import ChatPage from './pages/ChatPage.jsx';
import DocumentLibraryPage from './pages/DocumentLibraryPage.jsx';
import EvaluationsPage from './pages/EvaluationsPage.jsx';
import SettingsPage from './pages/SettingsPage.jsx';
import { INITIAL_CONVERSATIONS, YEARS } from './data/mockData.js';

import { API_BASE_URL } from './utils/config.js';
import { sanitizeUserError } from './utils/citationUtils.js';

const STORAGE_KEY = 'budgetiq_phase1_state_v1';
const SESSION_TOKEN_KEY = 'budgetiq_session_token';
const nowTime = () => new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
const newId = () => `msg-${Date.now()}-${Math.random().toString(36).slice(2,7)}`;

function loadSaved() {
  try { const raw = localStorage.getItem(STORAGE_KEY); if (!raw) return null; const parsed = JSON.parse(raw); return parsed && typeof parsed === 'object' ? parsed : null; } catch { return null; }
}

function getOrCreateSessionToken() {
  try {
    let token = localStorage.getItem(SESSION_TOKEN_KEY);
    if (!token) {
      token = crypto.randomUUID();
      localStorage.setItem(SESSION_TOKEN_KEY, token);
    }
    return token;
  } catch {
    return crypto.randomUUID();
  }
}

export default function App() {
  const saved = useMemo(loadSaved, []);
  const [page,setPage] = useState('chat');
  const [sidebarOpen,setSidebarOpen] = useState(false);
  const [sidebarCollapsed,setSidebarCollapsed] = useState(false);
  const [search,setSearch] = useState('');
  const [conversations,setConversations] = useState(Array.isArray(saved?.conversations) ? saved.conversations : INITIAL_CONVERSATIONS);
  const [activeId,setActiveId] = useState(saved?.activeId || null);
  const [messages,setMessages] = useState(() => saved?.conversations?.find(c => c.id === saved?.activeId)?.messages || []);
  const [input,setInput] = useState('');
  const [loading,setLoading] = useState(false);
  const [selectedYear,setSelectedYear] = useState(saved?.selectedYear || 'All Years');
  const [sourcesVisible,setSourcesVisible] = useState(saved?.sourcesVisible ?? true);
  const [feedback,setFeedback] = useState({});
  const [defaultYear,setDefaultYear] = useState(saved?.defaultYear || 'All Years');
  const [theme,setTheme] = useState(() => {
    try { return localStorage.getItem('budgetiq_theme') || 'dark'; } catch { return 'dark'; }
  });

  // Image state
  const [sessionToken] = useState(getOrCreateSessionToken);
  const [pendingImage, setPendingImage] = useState(null); // { file, previewUrl, name }
  const [activeImageId, setActiveImageId] = useState(null);
  const [activeSessionToken, setActiveSessionToken] = useState(sessionToken);

  // Synchronous request-concurrency & per-request cancellation guards
  const inFlightRef = useRef(false);
  const requestSeqRef = useRef(0);
  const abortControllerRef = useRef(null);
  const controllersRef = useRef({});
  const chatEpochRef = useRef(0);
  const lastSubmitRef = useRef({ key: '', at: 0 });

  const abortAllRequests = useCallback(() => {
    chatEpochRef.current += 1;
    Object.values(controllersRef.current).forEach((ctrl) => {
      try { ctrl.abort(); } catch {}
    });
    controllersRef.current = {};
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
  }, []);

  const cancelRequest = useCallback((assistantMsgId) => {
    const ctrl = controllersRef.current[assistantMsgId];
    if (ctrl) {
      try { ctrl.abort(); } catch {}
      delete controllersRef.current[assistantMsgId];
    }
    setMessages(current => current.map(m => (
      m.id === assistantMsgId
        ? {
            ...m,
            isPending: false,
            isStreaming: false,
            statusText: '',
            text: m.text ? `${m.text}\n\n*(Cancelled)*` : '*(Request cancelled)*',
          }
        : m
    )));
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem('budgetiq_theme', theme); } catch {}
  }, [theme]);

  useEffect(()=>{ try {localStorage.setItem(STORAGE_KEY,JSON.stringify({conversations,activeId,selectedYear,sourcesVisible,defaultYear,theme}));} catch {} },[conversations,activeId,selectedYear,sourcesVisible,defaultYear,theme]);
  useEffect(()=>{ try {const s=JSON.parse(localStorage.getItem('budgetiq_settings')||'null');if(s){if(typeof s.sourcesVisible==='boolean')setSourcesVisible(s.sourcesVisible);if(YEARS.includes(s.defaultYear))setDefaultYear(s.defaultYear);if(s.theme==='light'||s.theme==='dark')setTheme(s.theme);}}catch{} },[]);

  const startNewChat = () => {
    abortAllRequests();
    requestSeqRef.current += 1;
    inFlightRef.current = false;
    setActiveId(null);
    setMessages([]);
    setInput('');
    setSelectedYear(defaultYear);
    setPage('chat');
    setLoading(false);
    // Clear image state on new chat
    setPendingImage(null);
    setActiveImageId(null);
    setActiveSessionToken(sessionToken);
  };

  const selectConversation = id => {
    const conv=conversations.find(c=>c.id===id);
    if(!conv)return;
    abortAllRequests();
    requestSeqRef.current += 1;
    inFlightRef.current = false;
    setActiveId(id);
    setMessages(conv.messages || []);
    setSelectedYear(conv.year || 'All Years');
    setPage('chat');
    setInput('');
    setLoading(false);
    // Clear image state when switching conversation
    setPendingImage(null);
    setActiveImageId(null);
  };

  const handleImageSelect = useCallback((imageObj) => {
    setPendingImage(imageObj);
  }, []);

  const handleImageRemove = useCallback(() => {
    if (pendingImage?.previewUrl) {
      URL.revokeObjectURL(pendingImage.previewUrl);
    }
    setPendingImage(null);
  }, [pendingImage]);

  const ask = async (question, imageFile) => {
    const text = (question ?? input).trim();
    const imageToSend = imageFile || pendingImage;
    if (!text && !imageToSend) return;

    // Prevent accidental rapid double-click on identical question within 450ms
    const submitKey = `${text}|${selectedYear}|${Boolean(imageToSend?.file)}`;
    const nowTs = performance.now();
    if (lastSubmitRef.current.key === submitKey && nowTs - lastSubmitRef.current.at < 450) {
      return;
    }
    lastSubmitRef.current = { key: submitKey, at: nowTs };

    const epochAtStart = chatEpochRef.current;
    const requestSeq = ++requestSeqRef.current;
    const controller = new AbortController();
    const assistantMsgId = newId();
    controllersRef.current[assistantMsgId] = controller;

    const clickedAt = performance.now();
    const perfLog = (stage, extra = {}) => {
      console.info('[PERF_UI]', {
        seq: requestSeq,
        stage,
        elapsed_ms: Number((performance.now() - clickedAt).toFixed(2)),
        ...extra,
      });
    };
    perfLog('click_send');

    const currentId = activeId || `conversation-${Date.now()}`;
    const existing = conversations.find(c => c.id === currentId);

    const userMessage = {
      id: newId(),
      role: 'user',
      text: text || '(image)',
      imageUrl: imageToSend?.previewUrl || null,
      time: nowTime(),
    };
    const assistantPlaceholder = {
      id: assistantMsgId,
      role: 'assistant',
      responseId: 'groq-rag',
      title: 'BudgetIQ AI',
      text: '',
      sources: [],
      isPending: true,
      isStreaming: false,
      statusText: 'Queued — preparing request…',
      time: nowTime(),
    };

    const upsertAssistantMessage = (fields) => {
      if (epochAtStart !== chatEpochRef.current) return;
      setMessages(current => {
        const updated = current.map(m => (m.id === assistantMsgId ? { ...m, ...fields } : m));
        setConversations(prev => prev.map(c => c.id === currentId ? { ...c, year: selectedYear, messages: updated } : c));
        return updated;
      });
    };

    const nextMessages = [...(existing?.messages || messages), userMessage, assistantPlaceholder];
    const displayText = text || (imageToSend ? `[Image: ${imageToSend.name}]` : '');
    const title = displayText.length > 42 ? `${displayText.slice(0,42).trim()}…` : displayText;
    const conversation = {id:currentId, title:existing?.title || title, year:selectedYear, createdAt:existing?.createdAt || 'Just now', messages:nextMessages};

    setActiveId(currentId);
    setMessages(nextMessages);
    setInput('');
    setPendingImage(null);
    setPage('chat');
    setConversations(prev => [conversation, ...prev.filter(c => c.id !== currentId)]);

    let streamedText = '';
    try {
      let imageId = activeImageId;
      let currentSessionToken = activeSessionToken;

      if (imageToSend?.file) {
        upsertAssistantMessage({ statusText: 'Uploading and analyzing image…' });
        const formData = new FormData();
        formData.append('file', imageToSend.file);
        formData.append('conversation_id', currentId);
        formData.append('session_token', currentSessionToken);

        perfLog('image_upload_start');
        const uploadResp = await fetch(`${API_BASE_URL}/chat/upload-image`, {
          method: 'POST',
          body: formData,
          signal: controller.signal,
        });
        perfLog('image_upload_headers', {
          status: uploadResp.status,
          request_id: uploadResp.headers.get('X-Request-Id') || undefined,
        });

        if (!uploadResp.ok) {
          let detail = `Image upload failed (${uploadResp.status})`;
          try {
            const e = await uploadResp.json();
            if (e?.detail) detail = String(e.detail);
          } catch {}
          throw new Error(detail);
        }

        const uploadData = await uploadResp.json();
        perfLog('image_upload_done');
        if (epochAtStart !== chatEpochRef.current) return;
        imageId = uploadData.image_id;
        currentSessionToken = uploadData.session_token || currentSessionToken;
        setActiveImageId(imageId);
        setActiveSessionToken(currentSessionToken);
      }

      const payload = {
        question: text || 'Please describe this image.',
        financial_year: selectedYear && selectedYear !== 'All Years' ? selectedYear : null,
        conversation_id: currentId,
        ...(imageId ? { image_id: imageId } : {}),
        session_token: currentSessionToken,
      };

      const chatSendAt = performance.now();
      perfLog('request_start');
      const response = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'text/event-stream',
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      const backendRequestId = response.headers.get('X-Request-Id') || undefined;
      perfLog('first_response_received', {
        status: response.status,
        request_id: backendRequestId,
        network_ttfb_ms: Number((performance.now() - chatSendAt).toFixed(2)),
      });

      if (!response.ok) {
        let errorDetail = `Backend returned error (${response.status})`;
        try {
          const errData = await response.json();
          if (errData?.detail) {
            errorDetail = Array.isArray(errData.detail)
              ? errData.detail.map(d => d.msg || JSON.stringify(d)).join('; ')
              : String(errData.detail);
          }
        } catch {}
        throw new Error(errorDetail);
      }

      if (!response.body) {
        throw new Error('Streaming response body unavailable.');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = '';
      let gotFirstToken = false;
      let donePayload = null;
      let streamError = null;

      const processFrame = (rawFrame) => {
        const lines = rawFrame.split(/\r?\n/);
        let eventType = 'message';
        const dataLines = [];
        for (const line of lines) {
          if (line.startsWith('event:')) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
        if (dataLines.length === 0) return;
        let parsed = {};
        try {
          parsed = JSON.parse(dataLines.join('\n'));
        } catch {
          return;
        }

        if (eventType === 'status' && parsed.detail) {
          if (!gotFirstToken) {
            upsertAssistantMessage({ statusText: parsed.detail, isPending: true });
          }
        } else if (eventType === 'reset') {
          // Provider failed mid-stream; discard incomplete output and restart cleanly
          streamedText = '';
          gotFirstToken = false;
          upsertAssistantMessage({
            text: '',
            isPending: true,
            isStreaming: false,
            statusText: parsed.detail || 'Preparing your answer…',
          });
        } else if (eventType === 'token' && typeof parsed.token === 'string') {
          if (!gotFirstToken) {
            gotFirstToken = true;
            perfLog('first_token_received', {
              request_id: parsed.request_id || backendRequestId,
              ttft_ms: Number((performance.now() - chatSendAt).toFixed(2)),
            });
          }
          streamedText += parsed.token;
          upsertAssistantMessage({
            text: streamedText,
            isPending: false,
            isStreaming: true,
            statusText: '',
          });
        } else if (eventType === 'done') {
          donePayload = parsed;
        } else if (eventType === 'error') {
          streamError = parsed.detail || 'Streaming error from BudgetIQ backend.';
        }
      };

      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (epochAtStart !== chatEpochRef.current) {
            await reader.cancel().catch(() => {});
            return;
          }
          sseBuffer += decoder.decode(value, { stream: true });
          const frames = sseBuffer.split(/\r?\n\r?\n/);
          sseBuffer = frames.pop() || '';
          for (const frame of frames) {
            if (frame.trim()) processFrame(frame);
          }
          if (streamError) break;
        }
        const tail = sseBuffer + decoder.decode();
        if (tail.trim() && !streamError) processFrame(tail);
      } finally {
        reader.releaseLock();
      }

      if (epochAtStart !== chatEpochRef.current) return;
      if (streamError) {
        throw new Error(streamError);
      }

      const finalData = donePayload || { answer: streamedText, sources: [] };
      perfLog('full_response_received', {
        request_id: finalData.request_id || backendRequestId,
        chat_roundtrip_ms: Number((performance.now() - chatSendAt).toFixed(2)),
      });

      upsertAssistantMessage({
        text: finalData.answer ?? streamedText,
        sources: finalData.sources || [],
        mode: finalData.mode || 'rag',
        financial_year: finalData.financial_year,
        model: finalData.model,
        has_image_context: finalData.has_image_context || false,
        isPending: false,
        isStreaming: false,
        statusText: '',
      });
      perfLog('total_frontend_wait', { request_id: finalData.request_id || backendRequestId });
    } catch (err) {
      if (epochAtStart !== chatEpochRef.current) return;
      if (err.name === 'AbortError') {
        upsertAssistantMessage({
          isPending: false,
          isStreaming: false,
          statusText: '',
          text: streamedText ? `${streamedText}\n\n*(Cancelled)*` : '*(Request cancelled)*',
        });
        return;
      }
      const isConnectionError = err.name === 'TypeError' || err.message?.includes('Failed to fetch') || err.message?.includes('NetworkError');
      const errorText = isConnectionError
        ? `⚠️ Unable to reach BudgetIQ at ${API_BASE_URL || window.location.origin}. The server may be starting or temporarily unavailable. Please try again shortly.`
        : `⚠️ ${sanitizeUserError(err.message)}`;

      upsertAssistantMessage({
        title: isConnectionError ? 'Backend connection error' : 'BudgetIQ AI',
        text: errorText,
        sources: [],
        isError: true,
        isPending: false,
        isStreaming: false,
        statusText: '',
      });
      perfLog('request_error', { error: err.message });
    } finally {
      delete controllersRef.current[assistantMsgId];
    }
  };

  const handleFeedback=(id,type)=>setFeedback(prev=>({...prev,[id]:prev[id]===type?null:type}));

  return (
    <div className="app-shell">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        page={page}
        setPage={setPage}
        conversations={conversations}
        activeId={activeId}
        onNewChat={startNewChat}
        onSelectChat={selectConversation}
        search={search}
        setSearch={setSearch}
        collapsed={sidebarCollapsed}
        setCollapsed={setSidebarCollapsed}
      />
      <main className={`main-area ${sidebarCollapsed ? 'main-expanded' : ''}`}>
        <div className="mobile-brandbar">
          <button className="icon-button" onClick={() => setSidebarOpen(true)} aria-label="Open navigation">
            <Menu size={19} />
          </button>
          <span><MessageSquareText size={17} /> BudgetIQ</span>
        </div>
        {page === 'chat' ? (
          <ChatPage
            messages={messages}
            onAsk={ask}
            input={input}
            setInput={setInput}
            loading={loading}
            selectedYear={selectedYear}
            setSelectedYear={setSelectedYear}
            sourcesVisible={sourcesVisible}
            setSourcesVisible={setSourcesVisible}
            feedback={feedback}
            onFeedback={handleFeedback}
            onMenu={() => setSidebarOpen(true)}
            pendingImage={pendingImage}
            onImageSelect={handleImageSelect}
            onImageRemove={handleImageRemove}
            onCancelRequest={cancelRequest}
          />
        ) : page === 'docs' ? (
          <DocumentLibraryPage />
        ) : page === 'evals' ? (
          <EvaluationsPage />
        ) : (
          <SettingsPage
            sourcesVisible={sourcesVisible}
            setSourcesVisible={setSourcesVisible}
            defaultYear={defaultYear}
            setDefaultYear={setDefaultYear}
            theme={theme}
            setTheme={setTheme}
          />
        )}
        <footer className="app-footer">
          <span>BudgetIQ <b>·</b> Phase 7 (RAG + Vision Multi-Turn)</span>
          <span><Eye size={12} /> Official Indian Union Budget Documents (2017-18 to 2026-27)</span>
        </footer>
      </main>
    </div>
  );
}
