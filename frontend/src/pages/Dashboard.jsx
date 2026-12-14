import { useState, useEffect, useCallback, useRef } from 'react';
import { useAuth } from '../context/AuthContext';
import UploadZone from '../components/UploadZone';
import PdfList from '../components/PdfList';
import ChatPanel from '../components/ChatPanel';
import GraphOption from '../components/GraphOption';
import DocumentFilter from '../components/DocumentFilter';

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1024 / 1024).toFixed(2) + ' MB';
}

async function errorFrom(res, fallback) {
  const data = await res.json().catch(() => ({}));
  return data.error || fallback;
}

export default function Dashboard() {
  const { user, token, logout, expireSession, authFetch } = useAuth();
  const [pdfs, setPdfs] = useState([]);
  // In-flight browser uploads: { [tempId]: { name, progress } }
  const [uploads, setUploads] = useState({});
  const [errors, setErrors] = useState([]);
  // Off by default; tick it (or use "Build Graph" later) for relationship questions.
  const [buildGraph, setBuildGraph] = useState(false);
  // Knowledge-graph database status from the server.
  const [graphInfo, setGraphInfo] = useState({ configured: true, connected: true });
  const [selectedDocs, setSelectedDocs] = useState([]);
  const [confirmLogout, setConfirmLogout] = useState(false);
  const tempCounter = useRef(0);

  const addError = (message) => setErrors((prev) => [...prev, message]);

  const loadPdfs = useCallback(async () => {
    try {
      const res = await authFetch('/api/pdfs');
      if (res.status === 401) return; // authFetch has signed the user out
      if (!res.ok) throw new Error(await errorFrom(res, 'Could not load your PDFs'));
      const data = await res.json();
      if (data.graph) setGraphInfo(data.graph);
      // Keep placeholders for files that are still uploading from this browser.
      setPdfs((prev) => [
        ...prev.filter((p) => String(p.id).startsWith('tmp-') && p.status === 'uploading'),
        ...(data.pdfs || []),
      ]);
    } catch (e) {
      console.error(e);
    }
  }, [authFetch]);

  useEffect(() => { loadPdfs(); }, [loadPdfs]);

  // Poll while anything is in progress: faster while vectors are indexed
  // (seconds), slower while queued or while a graph builds (many minutes).
  useEffect(() => {
    const busy = pdfs.some((p) => ['indexing', 'uploading', 'queued'].includes(p.status) || p.graphQueued);
    if (!busy) return undefined;
    const active = pdfs.some((p) => p.status === 'indexing' && p.phase !== 'graph');
    const t = setInterval(loadPdfs, active ? 1500 : 5000);
    return () => clearInterval(t);
  }, [pdfs, loadPdfs]);

  const finishUpload = (tempId) => setUploads((prev) => {
    const next = { ...prev };
    delete next[tempId];
    return next;
  });

  // XMLHttpRequest instead of fetch: it reports upload progress.
  const handleUpload = useCallback((file) => {
    tempCounter.current += 1;
    const tempId = `tmp-${Date.now()}-${tempCounter.current}`;
    setPdfs((prev) => [{
      id: tempId,
      name: file.name,
      size: formatSize(file.size),
      uploadedAt: new Date().toLocaleString(),
      status: 'uploading',
      progress: 0,
    }, ...prev]);
    setUploads((prev) => ({ ...prev, [tempId]: { name: file.name, progress: 0 } }));

    const form = new FormData();
    form.append('file', file);
    form.append('buildGraph', buildGraph ? 'true' : 'false');
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/pdfs');
    xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const pct = Math.round((e.loaded / e.total) * 100);
      setPdfs((prev) => prev.map((x) => (x.id === tempId ? { ...x, progress: pct } : x)));
      setUploads((prev) => ({ ...prev, [tempId]: { name: file.name, progress: pct } }));
    };
    xhr.onload = () => {
      finishUpload(tempId);
      if (xhr.status === 401) return expireSession();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const { pdf } = JSON.parse(xhr.responseText);
          if (pdf) setPdfs((prev) => prev.map((x) => (x.id === tempId ? pdf : x)));
        } catch { /* the next poll shows it */ }
        loadPdfs();
        return undefined;
      }
      setPdfs((prev) => prev.filter((x) => x.id !== tempId));
      let msg = 'Upload failed';
      try { msg = JSON.parse(xhr.responseText).error || msg; } catch { /* keep default */ }
      addError(`${file.name}: ${msg}`);
      return undefined;
    };
    xhr.onerror = () => {
      finishUpload(tempId);
      setPdfs((prev) => prev.filter((x) => x.id !== tempId));
      addError(`${file.name}: network error`);
    };
    xhr.send(form);
  }, [loadPdfs, buildGraph, token, expireSession]);

  const handleRetry = async (id) => {
    try {
      const res = await authFetch(`/api/pdfs/${id}/retry`, { method: 'POST' });
      if (!res.ok) throw new Error(await errorFrom(res, 'Retry failed'));
      loadPdfs();
    } catch (e) {
      addError(e.message);
    }
  };

  const removePdf = async (id) => {
    const previous = pdfs;
    setPdfs(pdfs.filter((p) => p.id !== id));
    try {
      const res = await authFetch(`/api/pdfs/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(await errorFrom(res, 'Failed to remove the PDF'));
    } catch (e) {
      setPdfs(previous);
      addError(e.message);
    }
  };

  const handleBuildGraph = async (id) => {
    const setQueued = (queued) => setPdfs((prev) => prev.map((p) => (
      p.id === id ? { ...p, phase: queued ? 'graph-queued' : '', graphQueued: queued, ...(queued ? { warning: null } : {}) } : p
    )));
    setQueued(true);
    try {
      const res = await authFetch(`/api/pdfs/${id}/build-graph`, { method: 'POST' });
      if (!res.ok) throw new Error(await errorFrom(res, 'Failed to start the graph build'));
    } catch (e) {
      setQueued(false);
      addError(e.message);
    }
  };

  const toggleDoc = (id) => {
    setSelectedDocs((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const indexedPdfs = pdfs.filter((p) => p.status === 'indexed');
  // Ignore selected documents that have since been removed.
  const activeDocs = selectedDocs.filter((id) => indexedPdfs.some((p) => p.id === id));

  return (
    <div className="dash">
      <header className="dash-header">
        <h1>Document AI</h1>
        <div className="dash-header-right">
          <div className="user">{user.email}</div>
          <button className="btn btn-ghost btn-inline" onClick={() => setConfirmLogout(true)}>Log out</button>
        </div>
      </header>

      <div className="grid">
        <div className="panel">
          <h2>Upload PDFs</h2>
          <p className="hint">Add PDFs to your workspace. Max 25 MB each; several files are indexed one after another.</p>
          <UploadZone onUpload={handleUpload} />
          <GraphOption checked={buildGraph} onChange={setBuildGraph} graphInfo={graphInfo} />
          {Object.entries(uploads).map(([id, u]) => (
            <div key={id} className="upload-progress">
              <div className="upload-progress-label">Uploading {u.name}… {u.progress}%</div>
              <div className="progress"><div style={{ width: `${u.progress}%` }} /></div>
            </div>
          ))}
          {errors.length > 0 && (
            <div className="alert error spaced">
              {errors.map((msg, i) => <div key={i}>{msg}</div>)}
              <button type="button" className="btn btn-ghost btn-small" onClick={() => setErrors([])}>Dismiss</button>
            </div>
          )}
        </div>

        <div className="panel">
          <h2>Your PDFs</h2>
          <p className="hint">{pdfs.length} file{pdfs.length === 1 ? '' : 's'} in your workspace.</p>
          <PdfList items={pdfs} onRemove={removePdf} onBuildGraph={handleBuildGraph} onRetry={handleRetry} />
        </div>
      </div>

      {indexedPdfs.length > 0 && (
        <DocumentFilter pdfs={indexedPdfs} selected={activeDocs} onToggle={toggleDoc} onClear={() => setSelectedDocs([])} />
      )}

      <div className="panel section">
        <ChatPanel selectedDocIds={activeDocs} />
      </div>

      {confirmLogout && (
        <div className="modal-backdrop" onClick={() => setConfirmLogout(false)}>
          <div className="card modal" onClick={(e) => e.stopPropagation()}>
            <h1>Log out?</h1>
            <p className="subtitle">Are you sure you want to log out?</p>
            <div className="button-row">
              <button className="btn btn-ghost" onClick={() => setConfirmLogout(false)}>Cancel</button>
              <button className="btn" onClick={() => { setConfirmLogout(false); logout(); }}>Log out</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
