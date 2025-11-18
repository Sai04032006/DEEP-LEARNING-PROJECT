import { useState, useRef, useCallback } from "react";

const PREDICT_URL = import.meta.env.VITE_PREDICT_URL || "http://localhost:8000/predict";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const onFileSelected = useCallback((f) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }, []);

  function onFileChange(e) {
    const f = e.target.files && e.target.files[0];
    onFileSelected(f);
  }

  function clearAll() {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  async function upload() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(PREDICT_URL, { method: "POST", body: form });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError(err.message || String(err));
    } finally {
      setLoading(false);
    }
  }

  function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(true);
  }
  function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
  }
  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) onFileSelected(f);
  }

  return (
    <div className="app">
      <div className="header">
        <div>
          <div className="title">Sea Animal Classifier</div>
          <div className="subtitle">Powered by PyTorch + FastAPI</div>
        </div>
        <div className="subtitle">Model classes: 6</div>
      </div>

      <div className="main" style={{marginTop:16}}>
        <div className="uploader">
          <div className="controls">
            <input
              ref={inputRef}
              id="file-input"
              type="file"
              accept="image/*"
              onChange={onFileChange}
              style={{display:'none'}}
            />
            <button className="btn" onClick={() => inputRef.current && inputRef.current.click()}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" style={{marginRight:6}}>
                <path d="M12 3v12" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                <path d="M5 12l7-9 7 9" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                <path d="M21 21H3" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
              </svg>
              Choose Image
            </button>

            <button className="btn-ghost" onClick={clearAll}>Clear</button>
            <div style={{flex:1}}/>
            <button
              className="btn"
              onClick={upload}
              disabled={!file || loading}
              title={file ? "Upload & predict" : "Choose an image first"}
            >
              {loading ? <span className="spinner" /> : "Predict"}
            </button>
          </div>

          <div
            className={`drop ${dragOver ? 'dragover' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            role="button"
            tabIndex={0}
            onClick={() => inputRef.current && inputRef.current.click()}
            style={{cursor:'pointer'}}
          >
            {!preview ? (
              <div>
                <div style={{fontSize:18, fontWeight:700, color:'#083344'}}>Drop or click to select an image</div>
                <div style={{marginTop:6, color:'#5b6b74'}}>Supported: JPEG, PNG — best if animal centered</div>
              </div>
            ) : (
              <img src={preview} alt="preview" className="preview" />
            )}
          </div>
        </div>

        <div>
          <div className="card">
            <div className="pred-title">Prediction</div>

            {loading ? (
              <div style={{marginTop:18, textAlign:'center'}}><span className="spinner" /></div>
            ) : !result ? (
              <div style={{marginTop:20, color:'#6b7280'}}>Your predicted class will appear here.</div>
            ) : (
              <>
                <div style={{marginTop:8}} className="predicted">{result.class}</div>
                <div className="confidence">Confidence: {(result.confidence*100).toFixed(2)}%</div>

                <div style={{width:'100%', marginTop:12}} className="raw">
                  <strong>Raw:</strong>
                  <pre style={{margin:0, whiteSpace:'pre-wrap'}}>{JSON.stringify(result, null, 2)}</pre>
                </div>
              </>
            )}

            {error && <div style={{color:'#b91c1c', marginTop:8}}>{error}</div>}

            <div style={{marginTop:12}} className="tips">
              <strong>Tips:</strong>
              <ul style={{marginTop:6, paddingLeft:18}}>
                <li>Use clear images with the animal centered.</li>
                <li>Try multiple photos for low confidence cases.</li>
              </ul>
            </div>

            <div className="foot">Backend: <code>{PREDICT_URL}</code></div>
          </div>
        </div>
      </div>
    </div>
  );
}
