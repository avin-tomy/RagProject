import { useState, useEffect, useCallback, useRef } from 'react';
import { useAuth } from '../context/AuthContext';
import UploadZone from '../components/UploadZone';
import PdfList from '../components/PdfList';
import ChatPanel from '../components/ChatPanel';

const API = '';

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1024 / 1024).toFixed(2) + ' MB';
}

export default function Dashboard() {
  const { user, logout, authFetch } = useAuth();
  const [pdfs, setPdfs] = useState([]);
  // In-flight browser uploads: { [tempId]: { name, progress } }
  const [uploads, setUploads] = useState({});
  const [uploadErrors, setUploadErrors] = useState([]);
  // Off by default; tick it (or use "Build Graph" later) for relationship questions.
  const [buildGraph, setBuildGraph] = useState(false);
  // Knowledge-graph database status from the server: { configured, connected }
  const [graphInfo, setGraphInfo] = useState({ configured: true, connected: true });
  const [selectedDocs, setSelectedDocs] = useState([]);
  const [confirmLogout, setConfirmLogout] = useState(false);
  const tempCounter = useRef(0);

  const loadPdfs = useCallback(async () => {
    try {
      const res = await authFetch('/api/pdfs');
      if (res.status === 401) return;
      const data = await res.json();
      if (res.ok) {
        if (data.graph) setGraphInfo(data.graph);
        // Keep placeholders for files that are still uploading from this browser.
        setPdfs(prev => [
          ...prev.filter(p => String(p.id).startsWith('tmp-') && p.status === 'uploading'),
          ...(data.pdfs || []),
        ]);
      } else console.error('Failed to load PDFs:', data.error);
    } catch (e) { console.error(e); }
  }, [authFetch]);

  useEffect(() => { loadPdfs(); }, [loadPdfs]);

  useEffect(() => {
    const busy = pdfs.some(p => ['indexing', 'uploading', 'queued'].includes(p.status) || p.graphQueued);
    if (!busy) return;
    // Poll faster while something is actively indexing, slower while only queued.
    const active = pdfs.some(p => p.status === 'indexing');
    const t = setInterval(loadPdfs, active ? 1500 : 4000);
    return () => clearInterval(t);
  }, [pdfs, loadPdfs]);

  const finishUpload = (tempId) => setUploads(prev => {
    const next = { ...prev };
    delete next[tempId];
    return next;
  });

  const handleUpload = useCallback((file) => {
    tempCounter.current += 1;
    const tempId = `tmp-${Date.now()}-${tempCounter.current}`;
    const entry = {
      id: tempId,
      name: file.name,
      size: formatSize(file.size),
      uploadedAt: new Date().toLocaleString(),
      status: 'uploading',
      progress: 0,
      phase: '',
      graphEnabled: false,
    };
    setPdfs(prev => [entry, ...prev]);

    const form = new FormData();
    form.append('file', file);
    form.append('buildGraph', buildGraph ? 'true' : 'false');
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API}/api/pdfs`);
    xhr.setRequestHeader('Authorization', `Bearer ${localStorage.getItem('rag_token')}`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        setPdfs(prev => prev.map(x => x.id === tempId ? { ...x, progress: pct } : x));
        setUploads(prev => ({ ...prev, [tempId]: { name: file.name, progress: pct } }));
      }
    };
    xhr.onload = () => {
      finishUpload(tempId);
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data = JSON.parse(xhr.responseText);
          if (data.pdf) {
            setPdfs(prev => prev.map(x => x.id === tempId ? { ...data.pdf, id: data.pdf.id || data.pdf._id } : x));
          }
        } catch {}
        loadPdfs();
      } else {
        setPdfs(prev => prev.filter(x => x.id !== tempId));
        let msg = 'Upload failed';
        try { msg = JSON.parse(xhr.responseText).error || msg; } catch {}
        setUploadErrors(prev => [...prev, `${file.name}: ${msg}`]);
      }
    };
    xhr.onerror = () => {
      finishUpload(tempId);
      setPdfs(prev => prev.filter(x => x.id !== tempId));
      setUploadErrors(prev => [...prev, `${file.name}: network error`]);
    };
    setUploads(prev => ({ ...prev, [tempId]: { name: file.name, progress: 0 } }));
    xhr.send(form);
  }, [loadPdfs, buildGraph]);

  const handleRetry = async (id) => {
    try {
      const res = await authFetch(`/api/pdfs/${id}/retry`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Retry failed');
      loadPdfs();
    } catch (e) {
      setUploadErrors(prev => [...prev, e.message]);
    }
  };

  const removePdf = async (id) => {
    const prev = pdfs;
    setPdfs(pdfs.filter(p => (p.id || p._id) !== id));
    try {
      const res = await authFetch(`/api/pdfs/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('Failed to remove');
    } catch (e) {
      setPdfs(prev);
      alert(e.message || 'Failed to remove PDF');
    }
  };

  const handleBuildGraph = async (id) => {
    setPdfs(prev => prev.map(p => (p.id || p._id) === id ? { ...p, phase: 'graph-queued', graphQueued: true, warning: null } : p));
    try {
      const res = await authFetch(`/api/pdfs/${id}/build-graph`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to start graph build');
    } catch (e) {
      setPdfs(prev => prev.map(p => (p.id || p._id) === id ? { ...p, phase: '', graphQueued: false } : p));
      alert(e.message || 'Network error');
    }
  };

  const toggleDoc = (id) => {
    setSelectedDocs(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
  };

  const indexedPdfs = pdfs.filter(p => p.status === 'indexed');

  return (
    <div className="dash">
      <header className="dash-header">
        <div>
          <h1>Dashboard</h1>
        </div>
        <div className="dash-header-right">
          <div className="user">{user.email}</div>
          <button className="btn btn-ghost" style={{ width: 'auto' }} onClick={() => setConfirmLogout(true)}>Log out</button>
        </div>
      </header>

      <div className="grid">
        <div className="panel">
          <h2>Upload PDFs</h2>
          <p className="hint">Add PDFs to your workspace. Max 25 MB each; several files are indexed one after another.</p>
          <UploadZone onUpload={handleUpload} />
          <label style={{
            display: 'flex', alignItems: 'flex-start', gap: 10, marginTop: 14,
            padding: '12px 14px', borderRadius: 10, cursor: graphInfo.configured ? 'pointer' : 'not-allowed',
            opacity: graphInfo.configured ? 1 : 0.6,
            border: `1px solid ${buildGraph && graphInfo.configured ? 'var(--accent)' : 'var(--card-border)'}`,
            background: buildGraph && graphInfo.configured ? 'rgba(79,70,229,0.06)' : '#f9fafb',
            transition: 'all .15s',
          }}>
            <input type="checkbox" checked={buildGraph && graphInfo.configured} disabled={!graphInfo.configured}
              onChange={e => setBuildGraph(e.target.checked)}
              style={{ marginTop: 2, width: 16, height: 16, accentColor: 'var(--accent)' }} />
            <div>
              <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--text)' }}>
                Build knowledge graph
              </div>
              <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 2 }}>
                Recommended for questions about how things are connected. Extracts entities and relationships. The PDF is searchable right away; the graph is built in the background (a few minutes for large PDFs).
              </div>
              {!graphInfo.configured && (
                <div style={{ fontSize: 12, color: 'var(--danger)', marginTop: 4 }}>
                  Unavailable: the knowledge-graph database is not configured on the server.
                </div>
              )}
              {graphInfo.configured && !graphInfo.connected && (
                <div style={{ fontSize: 12, color: '#b45309', marginTop: 4 }}>
                  The graph database is not reachable right now. You can still tick this: graphs are built automatically once it reconnects.
                </div>
              )}
            </div>
          </label>
          {Object.entries(uploads).map(([id, u]) => (
            <div key={id} style={{ marginTop: 12 }}>
              <div style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 6 }}>
                Uploading {u.name}… {u.progress}%
              </div>
              <div className="progress"><div style={{ width: `${u.progress}%` }} /></div>
            </div>
          ))}
          {uploadErrors.length > 0 && (
            <div className="alert error" style={{ marginTop: 12 }}>
              {uploadErrors.map((msg, i) => <div key={i}>{msg}</div>)}
              <button type="button" className="btn btn-ghost" style={{ width: 'auto', padding: '4px 10px', fontSize: 12, marginTop: 6 }}
                onClick={() => setUploadErrors([])}>Dismiss</button>
            </div>
          )}
        </div>

        <div className="panel">
          <h2>Your PDFs</h2>
          <p className="hint">{pdfs.length} file{pdfs.length === 1 ? '' : 's'} in your workspace.</p>
          <PdfList items={pdfs.map(p => ({ id: p.id || p._id, name: p.name, size: p.size, uploadedAt: p.uploadedAt, status: p.status, phase: p.phase, progress: p.progress, graphEnabled: p.graphEnabled, error: p.error, warning: p.warning, queuePosition: p.queuePosition, canRetry: p.canRetry, graphQueued: p.graphQueued, graphState: p.graphState }))} onRemove={removePdf} onBuildGraph={handleBuildGraph} onRetry={handleRetry} />
        </div>
      </div>

      {indexedPdfs.length > 0 && (
        <div className="panel" style={{ marginTop: 20 }}>
          <h2 style={{ fontSize: 22, marginBottom: 12 }}>Document Filter</h2>
          <p className="hint">Select which documents to search.</p>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center', marginBottom: 8 }}>
            <button
              type="button"
              onClick={() => setSelectedDocs([])}
              style={{
                fontSize: 13, padding: '5px 12px', borderRadius: 999, cursor: 'pointer',
                border: `1px solid ${selectedDocs.length === 0 ? 'var(--accent)' : 'var(--card-border)'}`,
                background: selectedDocs.length === 0 ? 'var(--accent)' : '#f3f4f6',
                color: selectedDocs.length === 0 ? '#fff' : 'var(--text)',
              }}
            >
              All
            </button>
            {indexedPdfs.map(p => (
              <button
                key={p.id}
                type="button"
                onClick={() => toggleDoc(p.id)}
                style={{
                  fontSize: 13, padding: '5px 12px', borderRadius: 999, cursor: 'pointer',
                  border: `1px solid ${selectedDocs.includes(p.id) ? 'var(--accent)' : 'var(--card-border)'}`,
                  background: selectedDocs.includes(p.id) ? 'var(--accent)' : '#f3f4f6',
                  color: selectedDocs.includes(p.id) ? '#fff' : 'var(--text)',
                }}
              >
                {p.name}
              </button>
            ))}
            {selectedDocs.length === 0 && (
              <span style={{ fontSize: 11, color: 'var(--muted)', alignSelf: 'center', marginLeft: 4 }}>Searching all documents</span>
            )}
            {selectedDocs.length > 0 && (
              <span style={{ fontSize: 11, color: 'var(--muted)', alignSelf: 'center', marginLeft: 4 }}>Searching {selectedDocs.length} document{selectedDocs.length === 1 ? '' : 's'}</span>
            )}
          </div>
        </div>
      )}

      <div className="panel" style={{ marginTop: 20 }}>
        <ChatPanel pdfs={pdfs.map(p => ({ id: p.id || p._id, name: p.name, status: p.status }))} selectedDocIds={selectedDocs} />
      </div>

      {confirmLogout && (
        <div style={{
          position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.4)',
          display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000,
        }} onClick={() => setConfirmLogout(false)}>
          <div className="card" style={{ maxWidth: 360 }} onClick={e => e.stopPropagation()}>
            <h1 style={{ fontSize: 20 }}>Log out?</h1>
            <p className="subtitle">Are you sure you want to log out?</p>
            <div style={{ display: 'flex', gap: 10 }}>
              <button className="btn btn-ghost" onClick={() => setConfirmLogout(false)}>Cancel</button>
              <button className="btn" onClick={() => { setConfirmLogout(false); logout(); }}>Log out</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}