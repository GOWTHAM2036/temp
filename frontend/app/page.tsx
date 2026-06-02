"use client";

import { ChangeEvent, FormEvent, useMemo, useState } from "react";
import { FileUp, History, Search, Send, ShieldCheck, UploadCloud } from "lucide-react";

type Citation = {
  source_id: string;
  filename: string;
  score: number;
  excerpt: string;
  page_number?: number | null;
  section?: string | null;
  title?: string | null;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  confidence?: number;
};

type DocumentRecord = {
  document_id: string;
  filename: string;
  title?: string | null;
  source_type: string;
  chunk_count: number;
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState("demo-session");
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [status, setStatus] = useState("Ready");
  const latestConfidence = useMemo(() => {
    const latest = [...messages].reverse().find((message) => message.role === "assistant");
    return latest?.confidence ?? 0;
  }, [messages]);

  async function refreshDocuments() {
    const response = await fetch(`${API_BASE}/documents`);
    if (response.ok) {
      setDocuments(await response.json());
    }
  }

  async function uploadFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setStatus(`Uploading ${file.name}`);
    const body = new FormData();
    body.append("file", file);
    const response = await fetch(`${API_BASE}/upload`, { method: "POST", body });
    if (!response.ok) {
      setStatus(await response.text());
      return;
    }
    const data = await response.json();
    setStatus(`Indexed ${data.chunks_indexed} chunks from ${data.filename}`);
    await refreshDocuments();
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message) return;
    setInput("");
    setMessages((current) => [...current, { role: "user", content: message }]);
    setStatus("Retrieving evidence");
    const response = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId, top_k: 8 })
    });
    const data = await response.json();
    setMessages((current) => [
      ...current,
      {
        role: "assistant",
        content: data.answer,
        citations: data.citations,
        confidence: data.confidence
      }
    ]);
    setCitations(data.citations ?? []);
    setStatus(`Trace ${data.trace_id}`);
  }

  async function semanticSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const query = searchQuery.trim();
    if (!query) return;
    const response = await fetch(`${API_BASE}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 8 })
    });
    const data = await response.json();
    setCitations(data.results ?? []);
    setStatus(`Search trace ${data.trace_id}`);
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <ShieldCheck size={24} />
          <div>
            <h1>RAG Assistant</h1>
            <p>Grounded document intelligence</p>
          </div>
        </div>

        <label className="upload-zone">
          <UploadCloud size={28} />
          <span>Upload PDF, DOCX, TXT, CSV, JSON</span>
          <input type="file" onChange={uploadFile} />
        </label>

        <section className="side-section">
          <div className="section-title">
            <FileUp size={16} />
            <span>Documents</span>
          </div>
          <div className="document-list">
            {documents.length === 0 ? (
              <p className="muted">No documents indexed yet.</p>
            ) : (
              documents.map((document) => (
                <div className="document-row" key={document.document_id}>
                  <strong>{document.filename}</strong>
                  <span>{document.chunk_count} chunks</span>
                </div>
              ))
            )}
          </div>
        </section>

        <section className="side-section">
          <div className="section-title">
            <History size={16} />
            <span>Session</span>
          </div>
          <input
            className="session-input"
            value={sessionId}
            onChange={(event) => setSessionId(event.target.value)}
            aria-label="Session ID"
          />
        </section>
      </aside>

      <section className="chat-pane">
        <header className="topbar">
          <div>
            <strong>Assistant Workbench</strong>
            <span>{status}</span>
          </div>
          <div className="confidence">
            <span>Confidence</span>
            <strong>{Math.round(latestConfidence * 100)}%</strong>
          </div>
        </header>

        <div className="messages">
          {messages.length === 0 ? (
            <div className="empty-state">
              Ask a question after uploading documents. Answers are constrained to retrieved context.
            </div>
          ) : (
            messages.map((message, index) => (
              <article className={`message ${message.role}`} key={`${message.role}-${index}`}>
                <span>{message.role}</span>
                <p>{message.content}</p>
              </article>
            ))
          )}
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="Ask about your documents"
            aria-label="Message"
          />
          <button type="submit" title="Send message" aria-label="Send message">
            <Send size={18} />
          </button>
        </form>
      </section>

      <aside className="source-pane">
        <form className="search-box" onSubmit={semanticSearch}>
          <Search size={18} />
          <input
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Semantic search"
            aria-label="Semantic search"
          />
        </form>

        <div className="source-list">
          {citations.length === 0 ? (
            <p className="muted">Citations and search results appear here.</p>
          ) : (
            citations.map((citation, index) => (
              <article className="source-card" key={`${citation.source_id}-${index}`}>
                <div>
                  <strong>[{index + 1}] {citation.filename}</strong>
                  <span>{Math.round(citation.score * 100)}% match</span>
                </div>
                <p>{citation.excerpt}</p>
                <footer>
                  {citation.page_number ? <span>Page {citation.page_number}</span> : null}
                  {citation.section ? <span>{citation.section}</span> : null}
                </footer>
              </article>
            ))
          )}
        </div>
      </aside>
    </main>
  );
}
