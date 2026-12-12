import { useState, useRef, useCallback } from 'react';

const MAX_SIZE = 25 * 1024 * 1024; // 25 MB
export const MAX_FILES_PER_DROP = 10;

export default function UploadZone({ onUpload }) {
  const [drag, setDrag] = useState(false);
  const [errors, setErrors] = useState([]);
  const inputRef = useRef(null);

  const handleFiles = useCallback((fileList) => {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    const problems = [];
    if (files.length > MAX_FILES_PER_DROP) {
      problems.push(`You can add up to ${MAX_FILES_PER_DROP} PDFs at a time; only the first ${MAX_FILES_PER_DROP} were added.`);
    }
    for (const file of files.slice(0, MAX_FILES_PER_DROP)) {
      if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) {
        problems.push(`${file.name}: only PDF files are allowed.`);
        continue;
      }
      if (file.size > MAX_SIZE) {
        problems.push(`${file.name}: file too large (maximum ${MAX_SIZE / 1024 / 1024} MB).`);
        continue;
      }
      onUpload(file);
    }
    setErrors(problems);
  }, [onUpload]);

  const onDrop = (e) => {
    e.preventDefault();
    setDrag(false);
    handleFiles(e.dataTransfer.files);
  };

  return (
    <div>
      <div
        className={`dropzone ${drag ? 'drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
      >
        <div className="icon">📄</div>
        <div className="title">Drop PDFs here or click to browse</div>
        <div className="sub">PDF only · up to 25 MB each · up to {MAX_FILES_PER_DROP} at a time</div>
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          onChange={(e) => { handleFiles(e.target.files); e.target.value = ''; }}
        />
      </div>
      {errors.length > 0 && (
        <div className="alert error" style={{ marginTop: 12 }}>
          {errors.map((msg, i) => <div key={i}>{msg}</div>)}
        </div>
      )}
    </div>
  );
}
