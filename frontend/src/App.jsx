import React, { useMemo, useState } from "react";

const API_BASE = "http://localhost:8000";

export default function App() {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const canSubmit = useMemo(() => text.trim().length > 0 && !loading, [text, loading]);

  async function onPredict() {
    setError("");
    setResult(null);
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });

      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || `HTTP ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e?.message || "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  const badgeClass =
    result?.label === "TRUE"
      ? "badge true"
      : result?.label === "FALSE"
      ? "badge false"
      : "badge";

  return (
    <div className="page">
      <div className="card">
        <h1>Fake News Detector</h1>
        <p className="sub">
          Final output rule: <b>FINAL_TRUE = (Model Label == TRUE) AND (Word-by-Word Match == True)</b>.
           If KB match fails → <b>NOT_DETECTED</b>.
          </p>


        <textarea
          className="textarea"
          placeholder="Paste news text here..."
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={10}
        />

        <div className="row">
          <button className="btn" onClick={onPredict} disabled={!canSubmit}>
            {loading ? "Checking..." : "Predict"}
          </button>

          <button
            className="btn secondary"
            onClick={() => {
              setText("");
              setResult(null);
              setError("");
            }}
            disabled={loading}
          >
            Clear
          </button>
        </div>

        {error && <div className="alert error">Error: {error}</div>}

        {result && (
          <div className="result">
            <div className={badgeClass}> {result.label}</div>

            <div className="metrics">
              <div className="metric">
                <div className="k">Final Confidence</div>
                <div className="v">{result.confidence}</div>
              </div>
              <div className="metric">
                <div className="k">News Match Score</div>
                <div className="v">{result.match_score}</div>
              </div>
            </div>

            <div className="metrics" style={{ marginTop: 10 }}>
              <div className="metric">
                <div className="k">Model Label</div>
                <div className="v">{result.model_label}</div>
              </div>
              <div className="metric">
                <div className="k">Model Confidence</div>
                <div className="v">{result.model_confidence}</div>
              </div>
            </div>

            <div className="metrics" style={{ marginTop: 10 }}>
              <div className="metric">
                <div className="k">Word-by-Word Match</div>
                <div className="v">{String(result.word_by_word_match)}</div>
              </div>
              <div className="metric">
                <div className="k">Verified (KB + WordMatch + ModelAgree)</div>
                <div className="v">{String(result.verified)}</div>
              </div>
            </div>

            {result.detected_in_kb && (
              <div className="metric" style={{ marginTop: 10 }}>
                <div className="k">Matched Claim (KB)</div>
                <div className="v" style={{ fontSize: 13, fontWeight: 600, marginTop: 8 }}>
                  {result.matched_text}
                </div>
                <div className="k" style={{ marginTop: 8 }}>
                  KB Label: <b>{result.matched_label}</b>
                </div>
              </div>
            )}

            {result.reason && <div className="alert" style={{ marginTop: 12 }}>{result.reason}</div>}

            <details style={{ marginTop: 12 }}>
              <summary style={{ cursor: "pointer", color: "#b7c4e6" }}>View Debug Info</summary>
              <pre
                style={{
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  marginTop: 10,
                  background: "#0c1427",
                  border: "1px solid #223052",
                  padding: 12,
                  borderRadius: 14,
                  fontSize: 12,
                  color: "#e8eefc"
                }}
              >
                {JSON.stringify(result.analysis || {}, null, 2)}
              </pre>
            </details>
          </div>
        )}
      </div>

      <footer className="footer">
        Backend: <code>{API_BASE}</code>
      </footer>
    </div>
  );
}
