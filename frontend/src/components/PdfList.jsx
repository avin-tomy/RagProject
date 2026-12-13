function ProgressBar({ label, pct, indeterminate }) {
  return (
    <>
      <div className="progress-label"><span>{label}</span><span>{pct}%</span></div>
      <div className="progress-inline">
        <div className={indeterminate ? 'indeterminate' : ''} style={indeterminate ? undefined : { width: `${pct}%` }} />
      </div>
    </>
  );
}

function StatusLines({ item }) {
  return (
    <>
      {item.status === 'failed' && item.error && <div className="meta danger">{item.error}</div>}
      {item.status === 'queued' && (
        <div className="meta">
          Waiting to be indexed{item.queuePosition ? ` (position ${item.queuePosition} in queue)` : ''}…
        </div>
      )}
      {item.status === 'indexed' && !item.graphQueued && item.graphState === 'ready' && (
        <div className="meta success">Knowledge graph ready</div>
      )}
      {item.graphQueued && (
        <div className="meta">
          Searchable now · knowledge graph queued{item.queuePosition ? ` (position ${item.queuePosition})` : ''}…
        </div>
      )}
      {item.warning && item.status !== 'failed' && <div className="meta warning">{item.warning}</div>}
    </>
  );
}

export default function PdfList({ items, onRemove, onBuildGraph, onRetry }) {
  if (!items.length) {
    return <div className="empty">No PDFs uploaded yet. Drop one above to get started.</div>;
  }
  return (
    <div>
      {items.map((item) => {
        const inProgress = item.status === 'indexing' || item.status === 'uploading';
        const phase = item.phase || '';
        const progress = item.progress || 0;
        const vectorPct = phase === 'vectors' || item.status === 'uploading'
          ? progress
          : (phase === 'graph' || phase === 'done' ? 100 : 0);
        const graphPct = phase === 'graph' ? progress : 0;
        const canBuildGraph = item.status === 'indexed' && !item.graphQueued && (!item.graphEnabled || item.warning);
        const badge = ['indexing', 'queued'].includes(item.status) ? 'uploading' : item.status;
        return (
          <div className="pdf-item" key={item.id}>
            <div className="pdf-row">
              <div>
                <div className="name">{item.name}</div>
                <div className="meta">{item.size} · {item.uploadedAt}</div>
                <StatusLines item={item} />
              </div>
              <div className="pdf-actions">
                <span className={`badge ${badge}`}>{item.status}</span>
                {item.status === 'failed' && item.canRetry && (
                  <button className="btn btn-ghost btn-small" onClick={() => onRetry(item.id)}>Retry</button>
                )}
                {canBuildGraph && (
                  <button className="btn btn-ghost btn-small" onClick={() => onBuildGraph(item.id)}>Build Graph</button>
                )}
                {item.status !== 'uploading' && (
                  <button className="btn btn-ghost btn-small" onClick={() => onRemove(item.id)}>Remove</button>
                )}
              </div>
            </div>
            {inProgress && (
              <div className="pdf-progress">
                <ProgressBar label="Vector DB" pct={vectorPct} indeterminate={vectorPct === 0 && phase !== 'graph'} />
                {phase === 'graph' && <ProgressBar label="Graph DB" pct={graphPct} indeterminate={graphPct === 0} />}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
