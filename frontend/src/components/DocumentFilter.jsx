/** Pills to restrict questions to some of the indexed PDFs (none selected = all). */
export default function DocumentFilter({ pdfs, selected, onToggle, onClear }) {
  const count = selected.length;
  return (
    <div className="panel section">
      <h2>Document Filter</h2>
      <p className="hint">Select which documents to search.</p>
      <div className="pill-row">
        <button type="button" className={`pill${count === 0 ? ' active' : ''}`} onClick={onClear}>All</button>
        {pdfs.map((p) => (
          <button key={p.id} type="button" className={`pill${selected.includes(p.id) ? ' active' : ''}`} onClick={() => onToggle(p.id)}>
            {p.name}
          </button>
        ))}
        <span className="pill-note">
          {count === 0 ? 'Searching all documents' : `Searching ${count} document${count === 1 ? '' : 's'}`}
        </span>
      </div>
    </div>
  );
}
