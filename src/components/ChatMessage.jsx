import { Bot, UserRound, Copy, ThumbsUp, ThumbsDown, Check, X } from 'lucide-react';
import { useState, useMemo } from 'react';
import ReactMarkdown from 'react-markdown';
import SourceCard from './SourceCard.jsx';
import { groupSources, cleanAnswerText } from '../utils/citationUtils.js';

export default function ChatMessage({ message, sourcesVisible, feedback, onFeedback, onCancel }) {
  const [copied, setCopied] = useState(false);

  // Group raw source chunks into consolidated document citations
  const groupedSources = useMemo(() => {
    return groupSources(message.sources || []);
  }, [message.sources]);

  // Clean any accidental chunk ID occurrences from the response text
  const cleanedText = useMemo(() => {
    return cleanAnswerText(message.text || '');
  }, [message.text]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(cleanedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      setCopied(false);
    }
  };

  if (message.role === 'user') {
    return (
      <div className="message-row user-row message-enter">
        <div className="user-message">
          {message.imageUrl && (
            <img
              src={message.imageUrl}
              alt="Uploaded"
              className="chat-message-image"
              onClick={() => window.open(message.imageUrl, '_blank')}
            />
          )}
          {message.text && <div>{message.text}</div>}
          <div className="message-time">{message.time}</div>
        </div>
        <div className="user-avatar">
          <UserRound size={16} />
        </div>
      </div>
    );
  }

  const displayTitle = message.isError
    ? (message.title || 'Backend connection error')
    : 'BudgetIQ AI';

  return (
    <div className="message-row assistant-row message-enter">
      <div className="assistant-avatar">
        <Bot size={17} />
      </div>
      <div className="assistant-message">
        <div className="assistant-message-head">
          <strong>{displayTitle}</strong>
          {message.has_image_context && (
            <span className="image-context-pill">📷 Image Context</span>
          )}
          <span>{message.time}</span>
        </div>

        <div className="answer-text markdown-content">
          {message.isPending && !cleanedText ? (
            <div className="typing-bubble" style={{ padding: '4px 0', background: 'transparent', border: 'none' }}>
              <div className="typing-dots" aria-hidden="true">
                <span className="typing-dot" />
                <span className="typing-dot" />
                <span className="typing-dot" />
              </div>
              <div className="typing-label">
                {message.statusText || 'Queued — waiting to process…'}
              </div>
            </div>
          ) : (
            <ReactMarkdown>{cleanedText}</ReactMarkdown>
          )}
        </div>

        {(message.isPending || message.isStreaming) && onCancel && (
          <div className="message-actions">
            <button
              type="button"
              onClick={() => onCancel(message.id)}
              aria-label="Cancel request"
              title="Cancel this request"
            >
              <X size={14} />
              <span>{message.isStreaming ? 'Stop' : 'Cancel'}</span>
            </button>
          </div>
        )}

        {sourcesVisible && groupedSources.length > 0 && (
          <div className="sources-area">
            <div className="sources-heading">
              <span>Cited Documents</span>
              <span className="sources-count">{groupedSources.length}</span>
            </div>
            <div className="sources-list">
              {groupedSources.map((s) => (
                <SourceCard source={s} key={s.key} />
              ))}
            </div>
          </div>
        )}

        <div className="message-actions">
          <button onClick={copy} title="Copy answer" aria-label="Copy answer">
            {copied ? <Check size={14} /> : <Copy size={14} />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
          <button
            className={feedback === 'up' ? 'selected' : ''}
            onClick={() => onFeedback('up')}
            aria-label="Helpful answer"
            title="Helpful"
          >
            <ThumbsUp size={14} />
          </button>
          <button
            className={feedback === 'down' ? 'selected' : ''}
            onClick={() => onFeedback('down')}
            aria-label="Not helpful"
            title="Not helpful"
          >
            <ThumbsDown size={14} />
          </button>
        </div>
      </div>
    </div>
  );
}
