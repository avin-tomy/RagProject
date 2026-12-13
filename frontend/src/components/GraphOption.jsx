/** "Build knowledge graph" checkbox shown under the upload zone. */
export default function GraphOption({ checked, onChange, graphInfo }) {
  const available = graphInfo.configured;
  const active = checked && available;
  return (
    <label className={`option-card${active ? ' active' : ''}${available ? '' : ' disabled'}`}>
      <input type="checkbox" checked={active} disabled={!available} onChange={(e) => onChange(e.target.checked)} />
      <div>
        <div className="option-title">Build knowledge graph</div>
        <div className="option-text">
          Recommended for questions about how things are connected. Extracts entities and relationships.
          The PDF is searchable right away; the graph is built in the background (a few minutes for large PDFs).
        </div>
        {!available && (
          <div className="option-text danger">Unavailable: the knowledge-graph database is not configured on the server.</div>
        )}
        {available && !graphInfo.connected && (
          <div className="option-text warning">
            The graph database is not reachable right now. You can still tick this: graphs are built automatically once it reconnects.
          </div>
        )}
      </div>
    </label>
  );
}
