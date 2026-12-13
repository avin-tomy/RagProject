import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { useAuth } from '../context/AuthContext';

// UI-only messages (greeting, errors, failed questions) are flagged `local`
// and never sent to the model as conversation history.
const GREETING = { role: 'assistant', content: 'Hi! Ask me anything about your indexed PDFs.', local: true };
const MAX_HISTORY_SENT = 20;

function conversationHistory(messages) {
  return messages
    .filter((m) => !m.local)
    .slice(-MAX_HISTORY_SENT)
    .map(({ role, content }) => ({ role, content }));
}

function loadMessages(storageKey) {
  try {
    const saved = storageKey && JSON.parse(localStorage.getItem(storageKey) || 'null');
    if (Array.isArray(saved) && saved.length) return saved;
  } catch { /* ignore unreadable history */ }
  return [GREETING];
}

function Message({ message }) {
  const mine = message.role === 'user';
  return (
    <div className={`chat-row${mine ? ' mine' : ''}`}>
      <div className={`chat-bubble md${mine ? ' mine' : ''}${message.isError ? ' error' : ''}`}>
        {mine ? message.content : <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>}
      </div>
    </div>
  );
}

export default function ChatPanel({ selectedDocIds = [] }) {
  const { authFetch, user } = useAuth();
  const storageKey = user ? `rag_chat_${user.id}` : null;
  const [messages, setMessages] = useState(() => loadMessages(storageKey));
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    try {
      if (storageKey) localStorage.setItem(storageKey, JSON.stringify(messages));
    } catch { /* storage full or blocked: history just is not kept */ }
  }, [messages, storageKey]);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, busy]);

  // Start a new conversation when the document filter changes, so answers
  // don't mix context from different documents.
  const docsKey = selectedDocIds.join(',');
  const prevDocsKey = useRef(docsKey);
  useEffect(() => {
    if (prevDocsKey.current === docsKey) return;
    prevDocsKey.current = docsKey;
    setMessages((prev) => (prev.length > 1 ? [GREETING] : prev));
  }, [docsKey]);

  const clearChat = () => setMessages([GREETING]);

  const send = async (e) => {
    e?.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setInput('');
    const history = conversationHistory(messages);
    const withQuestion = [...messages, { role: 'user', content: question }];
    setMessages(withQuestion);
    setBusy(true);
    try {
      const res = await authFetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history, documentIds: selectedDocIds.length ? selectedDocIds : undefined }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Query failed');
      setMessages([...withQuestion, { role: 'assistant', content: data.answer }]);
    } catch (err) {
      // Neither the failed question nor the error is sent as history later.
      setMessages([
        ...messages,
        { role: 'user', content: question, local: true },
        { role: 'assistant', content: `Error: ${err.message}`, local: true, isError: true },
      ]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="chat">
      <div className="chat-header">
        <h2>Chat</h2>
        <button className="btn btn-ghost btn-inline" onClick={clearChat} disabled={messages.length <= 1}>Clear Chat</button>
      </div>
      <div className="chat-messages">
        {messages.map((m, i) => <Message key={i} message={m} />)}
        {busy && <div className="chat-thinking">Thinking…</div>}
        <div ref={endRef} />
      </div>
      <form className="chat-form" onSubmit={send}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your PDFs…"
          disabled={busy}
          maxLength={4000}
        />
        <button className="btn btn-inline" type="submit" disabled={busy || !input.trim()}>Send</button>
      </form>
    </div>
  );
}
