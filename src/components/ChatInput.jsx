import { Send, Loader2 } from 'lucide-react';

export default function ChatInput({ value, onChange, onSubmit, disabled }) {
  const isSendDisabled = !value.trim() || disabled;

  return (
    <div className="chat-input-wrap">
      <form
        className={`chat-input-form ${disabled ? 'is-disabled' : ''}`}
        onSubmit={(e) => {
          e.preventDefault();
          if (!isSendDisabled) onSubmit();
        }}
      >
        <textarea
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              if (!isSendDisabled) onSubmit();
            }
          }}
          rows={1}
          placeholder="Ask anything about India's Union Budget..."
          aria-label="Your budget question"
          disabled={disabled}
        />
        <button
          type="submit"
          disabled={isSendDisabled}
          aria-label={disabled ? 'Searching and generating answer...' : 'Send question'}
          className={`chat-send-btn ${disabled ? 'is-loading' : ''}`}
        >
          {disabled ? (
            <Loader2 size={16} className="btn-spinner" />
          ) : (
            <Send size={16} />
          )}
        </button>
      </form>
      <div className="input-footnote">
        <span>Enter to send · Shift + Enter for new line</span>
        <span>Powered by Groq · Official Union Budget Documents</span>
      </div>
    </div>
  );
}
