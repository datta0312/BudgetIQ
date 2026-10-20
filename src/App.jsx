import { useEffect, useMemo, useState } from 'react';
import { Menu, Eye, MessageSquareText } from 'lucide-react';
import Sidebar from './components/Sidebar.jsx';
import ChatPage from './pages/ChatPage.jsx';
import DocumentLibraryPage from './pages/DocumentLibraryPage.jsx';
import SettingsPage from './pages/SettingsPage.jsx';
import { INITIAL_CONVERSATIONS, YEARS } from './data/mockData.js';

import { API_BASE_URL } from './utils/config.js';

const STORAGE_KEY = 'budgetiq_phase1_state_v1';
const nowTime = () => new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
const newId = () => `msg-${Date.now()}-${Math.random().toString(36).slice(2,7)}`;
function loadSaved() {
  try { const raw = localStorage.getItem(STORAGE_KEY); if (!raw) return null; const parsed = JSON.parse(raw); return parsed && typeof parsed === 'object' ? parsed : null; } catch { return null; }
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

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem('budgetiq_theme', theme); } catch {}
  }, [theme]);

  useEffect(()=>{ try {localStorage.setItem(STORAGE_KEY,JSON.stringify({conversations,activeId,selectedYear,sourcesVisible,defaultYear,theme}));} catch {} },[conversations,activeId,selectedYear,sourcesVisible,defaultYear,theme]);
  useEffect(()=>{ try {const s=JSON.parse(localStorage.getItem('budgetiq_settings')||'null');if(s){if(typeof s.sourcesVisible==='boolean')setSourcesVisible(s.sourcesVisible);if(YEARS.includes(s.defaultYear))setDefaultYear(s.defaultYear);if(s.theme==='light'||s.theme==='dark')setTheme(s.theme);}}catch{} },[]);
  const startNewChat = () => {setActiveId(null);setMessages([]);setInput('');setSelectedYear(defaultYear);setPage('chat');setLoading(false);};
  const selectConversation = id => {const conv=conversations.find(c=>c.id===id);if(!conv)return;setActiveId(id);setMessages(conv.messages || []);setSelectedYear(conv.year || 'All Years');setPage('chat');setInput('');};
  const ask = async question => {
    const text = (question ?? input).trim(); if(!text || loading)return;
    const userMessage={id:newId(),role:'user',text,time:nowTime()};
    const currentId=activeId || `conversation-${Date.now()}`;
    const existing=conversations.find(c=>c.id===currentId);
    const nextMessages=[...(existing?.messages || messages),userMessage];
    const title=text.length>42 ? `${text.slice(0,42).trim()}…` : text;
    const conversation={id:currentId,title:existing?.title || title,year:selectedYear,createdAt:existing?.createdAt || 'Just now',messages:nextMessages};
    setActiveId(currentId);setMessages(nextMessages);setInput('');setPage('chat');setLoading(true);
    setConversations(prev=>[conversation,...prev.filter(c=>c.id!==currentId)]);

    try {
      const payload = {
        question: text,
        financial_year: selectedYear && selectedYear !== 'All Years' ? selectedYear : null,
      };

      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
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

      const data = await response.json();
      const modelLabel = data.model || 'Groq Qwen 3.8';
      const yearLabel = data.financial_year ? ` · FY ${data.financial_year}` : '';
      const assistantMessage = {
        id: newId(),
        role: 'assistant',
        responseId: 'groq-rag',
        title: 'BudgetIQ AI',
        text: data.answer,
        sources: data.sources || [],
        mode: data.mode || 'rag',
        financial_year: data.financial_year,
        model: data.model,
        time: nowTime(),
      };

      setMessages(current => {
        const updated = [...current, assistantMessage];
        setConversations(prev => prev.map(c => c.id === currentId ? { ...c, year: selectedYear, messages: updated } : c));
        return updated;
      });
    } catch (err) {
      const isConnectionError = err.name === 'TypeError' || err.message?.includes('Failed to fetch') || err.message?.includes('NetworkError');
      const errorText = isConnectionError
        ? `⚠️ Unable to connect to BudgetIQ backend at ${API_BASE_URL}.\n\nPlease ensure your FastAPI server is running:\n1. Open a terminal in the "backend" directory\n2. Activate venv: .\\venv\\Scripts\\Activate.ps1\n3. Run: uvicorn main:app --reload --port 8000\n\nOnce the backend is started, you can retry submitting your question.`
        : `⚠️ Error from BudgetIQ backend: ${err.message}`;

      const assistantErrorMessage = {
        id: newId(),
        role: 'assistant',
        title: 'Backend connection error',
        text: errorText,
        sources: [],
        isError: true,
        time: nowTime(),
      };

      setMessages(current => {
        const updated = [...current, assistantErrorMessage];
        setConversations(prev => prev.map(c => c.id === currentId ? { ...c, year: selectedYear, messages: updated } : c));
        return updated;
      });
    } finally {
      setLoading(false);
    }
  };
  const handleFeedback=(id,type)=>setFeedback(prev=>({...prev,[id]:prev[id]===type?null:type}));
  const pageTitle = page==='chat'?'Budget chat':page==='docs'?'Document library':'Settings';
  return <div className="app-shell"><Sidebar open={sidebarOpen} onClose={()=>setSidebarOpen(false)} page={page} setPage={setPage} conversations={conversations} activeId={activeId} onNewChat={startNewChat} onSelectChat={selectConversation} search={search} setSearch={setSearch} collapsed={sidebarCollapsed} setCollapsed={setSidebarCollapsed}/><main className={`main-area ${sidebarCollapsed?'main-expanded':''}`}><div className="mobile-brandbar"><button className="icon-button" onClick={()=>setSidebarOpen(true)} aria-label="Open navigation"><Menu size={19}/></button><span><MessageSquareText size={17}/> BudgetIQ</span></div>{page==='chat' ? <ChatPage messages={messages} onAsk={ask} input={input} setInput={setInput} loading={loading} selectedYear={selectedYear} setSelectedYear={setSelectedYear} sourcesVisible={sourcesVisible} setSourcesVisible={setSourcesVisible} feedback={feedback} onFeedback={handleFeedback} onMenu={()=>setSidebarOpen(true)}/> : page==='docs' ? <DocumentLibraryPage/> : <SettingsPage sourcesVisible={sourcesVisible} setSourcesVisible={setSourcesVisible} defaultYear={defaultYear} setDefaultYear={setDefaultYear} theme={theme} setTheme={setTheme}/>}<footer className="app-footer"><span>BudgetIQ <b>·</b> Phase 6 (RAG Chatbot with Groq LLM)</span><span><Eye size={12}/> Official Indian Union Budget Documents (2017-18 to 2026-27)</span></footer></main></div>;
}

