import { Landmark, Plus, Search, MessageSquare, FileText, Settings, X, PanelLeftClose, ShieldCheck } from 'lucide-react';

export default function Sidebar({ open, onClose, page, setPage, conversations, activeId, onNewChat, onSelectChat, search, setSearch, collapsed, setCollapsed }) {
  const filtered = conversations.filter(c => c.title.toLowerCase().includes(search.toLowerCase()));
  return <>
    {open && <button className="sidebar-overlay" aria-label="Close navigation" onClick={onClose} />}
    <aside className={`sidebar ${open ? 'sidebar-open' : ''} ${collapsed ? 'sidebar-collapsed' : ''}`}>
      <div className="brand-row"><div className="brand-mark"><Landmark size={21}/></div><div className="brand-copy"><div className="brand-name">BudgetIQ <span className="brand-tag">DEMO</span></div><div className="brand-subtitle">Government Budget Intelligence</div></div><button className="icon-button mobile-close" onClick={onClose} aria-label="Close sidebar"><X size={18}/></button><button className="icon-button desktop-collapse" onClick={() => setCollapsed(!collapsed)} aria-label="Collapse sidebar"><PanelLeftClose size={17}/></button></div>
      <div className="sidebar-main"><button className="new-chat-button" onClick={onNewChat}><Plus size={17}/><span>New conversation</span></button>
        <div className="sidebar-search"><Search size={15}/><input aria-label="Search conversations" placeholder="Search history..." value={search} onChange={e => setSearch(e.target.value)}/></div>
        <div className="side-label">Recent conversations <span>{filtered.length}</span></div>
        <div className="conversation-list">{filtered.length ? filtered.map(c => <button key={c.id} className={`conversation-item ${activeId === c.id ? 'active' : ''}`} onClick={() => {onSelectChat(c.id); onClose();}} title={c.title}><MessageSquare size={15}/><span>{c.title}</span></button>) : <p className="side-empty">No matching conversations</p>}</div>
        <div className="side-label nav-label">Workspace</div>
        <nav className="side-nav">
          <button className={page === 'chat' ? 'active' : ''} onClick={() => {setPage('chat');onClose();}}><MessageSquare size={16}/><span>Budget chat</span></button>
          <button className={page === 'docs' ? 'active' : ''} onClick={() => {setPage('docs');onClose();}}><FileText size={16}/><span>Document library</span></button>
          <button className={page === 'evals' ? 'active' : ''} onClick={() => {setPage('evals');onClose();}}><ShieldCheck size={16}/><span>AI Evaluations</span></button>
          <button className={page === 'settings' ? 'active' : ''} onClick={() => {setPage('settings');onClose();}}><Settings size={16}/><span>Settings</span></button>
        </nav>
      </div>
      <div className="sidebar-footer"><div className="avatar">BI</div><div className="profile-copy"><strong>BudgetIQ</strong><span><i/> Phase 6 · Groq RAG</span></div></div>
    </aside>
  </>;
}
