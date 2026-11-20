import { useRef } from 'react';
import { Send, Loader2, Paperclip, X } from 'lucide-react';

export default function ChatInput({ value, onChange, onSubmit, disabled, onImageSelect, pendingImage, onImageRemove }) {
  const fileRef = useRef(null);
  const isSendDisabled = (!value.trim() && !pendingImage) || disabled;

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    // Validate type
    const allowed = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!allowed.includes(file.type)) {
      alert('Only PNG and JPEG images are supported.');
      e.target.value = '';
      return;
    }
    // Validate size (10 MB)
    if (file.size > 10 * 1024 * 1024) {
      alert('Image must be under 10 MB.');
      e.target.value = '';
      return;
    }
    const previewUrl = URL.createObjectURL(file);
    onImageSelect?.({ file, previewUrl, name: file.name });
    e.target.value = '';
  };

  return (
    <div className="chat-input-wrap">
      {pendingImage && (
        <div className="image-preview-bar">
          <img src={pendingImage.previewUrl} alt="Selected" className="image-preview-thumbnail" />
          <span className="image-preview-name" title={pendingImage.name}>{pendingImage.name}</span>
          <button
            type="button"
            className="image-remove-btn"
            onClick={() => onImageRemove?.()}
            aria-label="Remove image"
            disabled={disabled}
          >
            <X size={13} />
          </button>
        </div>
      )}
      <form
        className={`chat-input-form ${disabled ? 'is-disabled' : ''}`}
        onSubmit={(e) => {
          e.preventDefault();
          if (!isSendDisabled) onSubmit();
        }}
      >
        <input
          ref={fileRef}
          type="file"
          accept="image/png,image/jpeg,image/jpg"
          style={{ display: 'none' }}
          onChange={handleFileChange}
          disabled={disabled}
        />
        <button
          type="button"
          className={`image-attach-btn ${pendingImage ? 'has-image' : ''}`}
          onClick={() => fileRef.current?.click()}
          disabled={disabled}
          aria-label="Attach image"
          title="Attach image"
        >
          <Paperclip size={15} />
        </button>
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
          placeholder={pendingImage ? 'Ask a question about this image...' : "Ask anything about India's Union Budget..."}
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
