import { useEffect, useRef } from 'react';
import { CalendarDays, Eye, EyeOff, Menu, Sparkles } from 'lucide-react';
import WelcomeScreen from '../components/WelcomeScreen.jsx';
import ChatMessage from '../components/ChatMessage.jsx';
import ChatInput from '../components/ChatInput.jsx';
import { YEARS } from '../data/mockData.js';

export default function ChatPage({
  messages,
  onAsk,
  input,
  setInput,
  loading,
  selectedYear,
  setSelectedYear,
  sourcesVisible,
  setSourcesVisible,
  feedback,
  onFeedback,
  onMenu,
  pendingImage,
  onImageSelect,
  onImageRemove,
}) {
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, loading]);

  return (
    <section className="chat-page">
      <header className="topbar">
        <div className="topbar-title">
          <button className="icon-button mobile-menu" onClick={onMenu} aria-label="Open menu">
            <Menu size={19} />
          </button>
          <div>
            <h2>
              Union Budget Assistant <span className="status-pill"><i /> Groq RAG</span>
            </h2>
            <p>Explore official Indian Union Budget documents across financial years</p>
          </div>
        </div>
        <div className="topbar-controls">
          <label className="year-select">
            <CalendarDays size={15} />
            <span>Year</span>
            <select
              value={selectedYear}
              onChange={(e) => setSelectedYear(e.target.value)}
              aria-label="Select budget year"
            >
              {YEARS.map((y) => (
                <option key={y} value={y}>
                  {y === 'All Years' ? y : `FY ${y}`}
                </option>
              ))}
            </select>
          </label>
          <button
            className={`source-toggle ${sourcesVisible ? 'on' : ''}`}
            onClick={() => setSourcesVisible(!sourcesVisible)}
            type="button"
          >
            {sourcesVisible ? <Eye size={15} /> : <EyeOff size={15} />}
            <span>Sources {sourcesVisible ? 'on' : 'off'}</span>
          </button>
        </div>
      </header>

      <div className="chat-scroll">
        {messages.length === 0 ? (
          <WelcomeScreen onAsk={onAsk} />
        ) : (
          <div className="messages-list">
            {messages.map((m, i) => (
              <ChatMessage
                key={m.id || `${m.role}-${i}`}
                message={m}
                sourcesVisible={sourcesVisible}
                feedback={feedback[m.id]}
                onFeedback={(type) => onFeedback(m.id, type)}
              />
            ))}
            {loading && (
              <div className="typing-row message-enter" role="status" aria-live="polite">
                <div className="assistant-avatar thinking-avatar">
                  <Sparkles size={16} />
                </div>
                <div className="typing-bubble">
                  <div className="typing-dots" aria-hidden="true">
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                  </div>
                  <div className="typing-label">
                    Retrieving budget excerpts…
                  </div>
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      <ChatInput
        value={input}
        onChange={setInput}
        onSubmit={() => onAsk(input, pendingImage)}
        disabled={loading}
        onImageSelect={onImageSelect}
        pendingImage={pendingImage}
        onImageRemove={onImageRemove}
      />
    </section>
  );
}
