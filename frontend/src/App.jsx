import React, { useState, useEffect } from "react";
import "./App.css";

function App() {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loginError, setLoginError] = useState("");

  const [sourceMode, setSourceMode] = useState("upload");
  const [cameraUrl, setCameraUrl] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);

  const [streamUrl, setStreamUrl] = useState(null);
  const [smoothVideoUrl, setSmoothVideoUrl] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [confidence, setConfidence] = useState(0.35);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [showRibbon, setShowRibbon] = useState(true);
  const [cleanRecordMode, setCleanRecordMode] = useState(false);

  // Press 'H' on keyboard anytime to toggle Clean Screen-Record Mode
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key.toLowerCase() === "h" && isAuthenticated) {
        setCleanRecordMode((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isAuthenticated]);

  useEffect(() => {
    let pollTimer;
    if (sessionId && isAuthenticated) {
      pollTimer = setInterval(async () => {
        try {
          const res = await fetch(`http://127.0.0.1:8000/api/sessions/${sessionId}`);
          if (res.ok) {
            const data = await res.json();
            setResult(data);
            // Automatically upgrade to locked-FPS smooth HTML5 MP4 once ready
            if (data.smooth_video_ready && data.smooth_video_url) {
              setSmoothVideoUrl(data.smooth_video_url);
              clearInterval(pollTimer);
            } else if (data.is_finished) {
              clearInterval(pollTimer);
            }
          }
        } catch (err) {
          console.error("Telemetry polling error:", err);
        }
      }, 300);
    }
    return () => clearInterval(pollTimer);
  }, [sessionId, isAuthenticated]);

  const handleLogin = (e) => {
    e.preventDefault();
    if (
      (username === "admin" && password === "fall123") ||
      (username === "care" && password === "guard2026")
    ) {
      setIsAuthenticated(true);
      setLoginError("");
    } else {
      setLoginError("Invalid credentials. Click Safety Lead Access below.");
    }
  };

  const stopActiveSession = async () => {
    if (sessionId) {
      try {
        await fetch(`http://127.0.0.1:8000/api/sessions/${sessionId}/stop`, { method: "POST" });
      } catch (e) {}
    }
    setStreamUrl(null);
    setSmoothVideoUrl(null);
    setSessionId(null);
    setResult(null);
    setError(null);
    setCleanRecordMode(false);
  };

  const handleFileUploadAndStream = async (file) => {
    if (!file) return;
    await stopActiveSession();
    setSelectedFile(file);
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("confidence", confidence);

    try {
      const response = await fetch("http://127.0.0.1:8000/api/upload-video", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Upload failed.");
      setSessionId(data.session_id);
      setStreamUrl(data.stream_url);
      setResult(data);
    } catch (err) {
      setError(err.message || "Backend connection error.");
    } finally {
      setLoading(false);
    }
  };

  const handleConnectLiveCamera = async (e) => {
    if (e) e.preventDefault();
    if (!cameraUrl.trim()) {
      setError("Enter an RTSP/HTTP camera link or webcam ID (0).");
      return;
    }
    await stopActiveSession();
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("camera_url", cameraUrl.trim());
    formData.append("confidence", confidence);

    try {
      const response = await fetch("http://127.0.0.1:8000/api/connect-live-camera", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Camera connection failed.");
      setSessionId(data.session_id);
      setStreamUrl(data.stream_url);
      setResult(data);
    } catch (err) {
      setError(err.message || "Camera connection failed.");
    } finally {
      setLoading(false);
    }
  };

  const formatTime = (sec) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  // ============================================================================
  // 1. BIO-SAFETY STATION PORTAL
  // ============================================================================
  if (!isAuthenticated) {
    return (
      <div
        style={{
          minHeight: "100vh",
          background: "radial-gradient(circle at 50% 0%, #0f2942 0%, #060b14 60%, #03060c 100%)",
          color: "#f1f5f9",
          fontFamily: "'Inter', system-ui, sans-serif",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          padding: "24px",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            padding: "6px 16px",
            borderRadius: "999px",
            background: "rgba(56, 189, 248, 0.1)",
            border: "1px solid rgba(56, 189, 248, 0.3)",
            color: "#38bdf8",
            fontSize: "0.74rem",
            fontWeight: "700",
            letterSpacing: "1px",
            marginBottom: "22px",
          }}
        >
          <span>●</span> SPATIOTEMPORAL POSE + LSTM SAFETY ENGINE
        </div>

        <div
          style={{
            width: "100%",
            maxWidth: "460px",
            background: "rgba(11, 18, 32, 0.82)",
            backdropFilter: "blur(18px)",
            border: "1px solid rgba(56, 189, 248, 0.22)",
            borderRadius: "24px",
            padding: "36px",
            boxShadow: "0 25px 70px rgba(0, 0, 0, 0.75)",
          }}
        >
          <div style={{ textAlign: "center", marginBottom: "26px" }}>
            <div
              style={{
                width: "54px",
                height: "54px",
                margin: "0 auto 14px auto",
                borderRadius: "16px",
                background: "linear-gradient(135deg, #0284c7, #38bdf8)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "1.5rem",
                boxShadow: "0 0 25px rgba(56, 189, 248, 0.4)",
              }}
            >
              🛡️
            </div>
            <h1 style={{ margin: "0 0 6px 0", fontSize: "1.75rem", fontWeight: "900" }}>
              FallGuard <span style={{ color: "#38bdf8" }}>AI</span>
            </h1>
            <p style={{ margin: 0, fontSize: "0.84rem", color: "#94a3b8" }}>
              17-Keypoint Skeletal Tracking • Trained on URFD, Le2i & NTU RGB+D
            </p>
          </div>

          <div style={{ display: "flex", gap: "10px", marginBottom: "22px" }}>
            <button
              type="button"
              onClick={() => setIsAuthenticated(true)}
              style={{
                flex: 1,
                padding: "12px",
                borderRadius: "12px",
                border: "1px solid #38bdf8",
                background: "rgba(56, 189, 248, 0.14)",
                color: "#7dd3fc",
                fontWeight: "700",
                fontSize: "0.82rem",
                cursor: "pointer",
              }}
            >
              ⚡ Safety Lead Access
            </button>
            <button
              type="button"
              onClick={() => setIsAuthenticated(true)}
              style={{
                flex: 1,
                padding: "12px",
                borderRadius: "12px",
                border: "1px solid #334155",
                background: "rgba(30, 41, 59, 0.5)",
                color: "#cbd5e1",
                fontWeight: "700",
                fontSize: "0.82rem",
                cursor: "pointer",
              }}
            >
              🏥 Care Ward Access
            </button>
          </div>

          <form onSubmit={handleLogin}>
            <input
              type="text"
              placeholder="Station Operator ID (admin)"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              style={{
                width: "100%",
                boxSizing: "border-box",
                padding: "12px 14px",
                background: "#060b14",
                border: "1px solid #1e293b",
                borderRadius: "10px",
                color: "#f8fafc",
                marginBottom: "12px",
              }}
            />
            <input
              type="password"
              placeholder="Passcode (fall123)"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              style={{
                width: "100%",
                boxSizing: "border-box",
                padding: "12px 14px",
                background: "#060b14",
                border: "1px solid #1e293b",
                borderRadius: "10px",
                color: "#f8fafc",
                marginBottom: "16px",
              }}
            />
            {loginError && <div style={{ color: "#fb7185", fontSize: "0.78rem", marginBottom: "12px" }}>{loginError}</div>}
            <button
              type="submit"
              style={{
                width: "100%",
                padding: "13px",
                borderRadius: "12px",
                border: "none",
                background: "linear-gradient(90deg, #0284c7, #38bdf8)",
                color: "#04121d",
                fontWeight: "800",
                cursor: "pointer",
              }}
            >
              Initialize Vision Monitor
            </button>
          </form>
        </div>
      </div>
    );
  }

  // Telemetry state (Triggers Alert at > 50% fall score)
  const peopleCurrent = result?.people_current ?? 0;
  const peoplePeak = result?.people_peak ?? 0;
  const alertCount = result?.alert_count ?? 0;
  const fallScore = result?.fall_score ?? 0.0;
  const riskPct = Math.round(fallScore * 100);
  const events = result?.events ?? [];
  const isAlert = alertCount > 0 || riskPct > 50;
  const hasActiveMedia = Boolean(smoothVideoUrl || streamUrl);

  // ============================================================================
  // 2. FULL-SCREEN MONITOR (SILKY-SMOOTH MP4 LOOP + TOP-CENTER BIO-RIBBON)
  // ============================================================================
  return (
    <div
      style={{
        position: "relative",
        width: "100vw",
        height: "100vh",
        background: "#03060c",
        overflow: "hidden",
        fontFamily: "'Inter', system-ui, sans-serif",
        color: "#f8fafc",
      }}
    >
      {/* FULL-SCREEN VIDEO PLAYER (Upgrades seamlessly to smooth H.264 MP4) */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "radial-gradient(circle at center, #0b172a 0%, #03060c 100%)",
        }}
      >
        {!hasActiveMedia ? (
          <div
            style={{
              width: "100%",
              maxWidth: "490px",
              background: "rgba(11, 18, 32, 0.78)",
              backdropFilter: "blur(16px)",
              border: "1px solid rgba(56, 189, 248, 0.25)",
              borderRadius: "22px",
              padding: "30px",
              boxShadow: "0 25px 60px rgba(0,0,0,0.7)",
              zIndex: 20,
            }}
          >
            <h2 style={{ margin: "0 0 6px 0", fontSize: "1.35rem", textAlign: "center" }}>
              Select Video or Live Camera
            </h2>
            <p style={{ margin: "0 0 20px 0", fontSize: "0.82rem", color: "#94a3b8", textAlign: "center" }}>
              Real-time preview + smooth full-FPS playback ready for screen recording
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: "8px",
                background: "#060b14",
                padding: "5px",
                borderRadius: "12px",
                marginBottom: "18px",
              }}
            >
              <button
                type="button"
                onClick={() => setSourceMode("upload")}
                style={{
                  padding: "9px",
                  borderRadius: "8px",
                  border: "none",
                  background: sourceMode === "upload" ? "#38bdf8" : "transparent",
                  color: sourceMode === "upload" ? "#04121d" : "#94a3b8",
                  fontWeight: "800",
                  fontSize: "0.8rem",
                  cursor: "pointer",
                }}
              >
                📁 Upload Video
              </button>
              <button
                type="button"
                onClick={() => setSourceMode("live_url")}
                style={{
                  padding: "9px",
                  borderRadius: "8px",
                  border: "none",
                  background: sourceMode === "live_url" ? "#38bdf8" : "transparent",
                  color: sourceMode === "live_url" ? "#04121d" : "#94a3b8",
                  fontWeight: "800",
                  fontSize: "0.8rem",
                  cursor: "pointer",
                }}
              >
                📡 Live CCTV Stream
              </button>
            </div>

            {sourceMode === "upload" ? (
              <label
                style={{
                  display: "block",
                  border: "2px dashed #1e3a5f",
                  borderRadius: "14px",
                  padding: "28px 16px",
                  cursor: "pointer",
                  background: "#060b14",
                  textAlign: "center",
                }}
              >
                <div style={{ fontSize: "2rem", marginBottom: "8px" }}>🎞️</div>
                <div style={{ fontSize: "0.9rem", fontWeight: "700", color: "#38bdf8" }}>
                  {loading ? "Starting..." : "Choose Video File (.mp4 / .avi / .mov)"}
                </div>
                <div style={{ fontSize: "0.73rem", color: "#64748b", marginTop: "4px" }}>
                  Plays live immediately & locks into smooth full-FPS loop
                </div>
                <input
                  type="file"
                  accept="video/*"
                  onChange={(e) => handleFileUploadAndStream(e.target.files[0])}
                  hidden
                />
              </label>
            ) : (
              <form onSubmit={handleConnectLiveCamera}>
                <input
                  type="text"
                  placeholder="rtsp://user:pass@192.168.1.50:554/stream1 or 0"
                  value={cameraUrl}
                  onChange={(e) => setCameraUrl(e.target.value)}
                  style={{
                    width: "100%",
                    boxSizing: "border-box",
                    padding: "12px 14px",
                    background: "#060b14",
                    border: "1px solid #1e3a5f",
                    borderRadius: "10px",
                    color: "#f8fafc",
                    fontSize: "0.85rem",
                    fontFamily: "monospace",
                    marginBottom: "12px",
                  }}
                />
                <button
                  type="submit"
                  disabled={loading}
                  style={{
                    width: "100%",
                    padding: "13px",
                    background: "linear-gradient(90deg, #0284c7, #38bdf8)",
                    color: "#04121d",
                    border: "none",
                    borderRadius: "10px",
                    fontWeight: "800",
                    cursor: "pointer",
                  }}
                >
                  {loading ? "Connecting..." : "📡 Connect Camera Feed"}
                </button>
              </form>
            )}
          </div>
        ) : smoothVideoUrl ? (
          /* LOCKED FULL-FPS NATIVE VIDEO PLAYBACK (ZERO STUTTER FOR SCREEN RECORDING) */
          <video
            src={smoothVideoUrl}
            autoPlay
            loop
            muted
            playsInline
            style={{ width: "100%", height: "100%", objectFit: "fill" }}
          />
        ) : (
          /* INSTANT LIVE PREVIEW WHILE SMOOTH MP4 ENCODES */
          <img
            src={streamUrl}
            alt="FallGuard Live Preview"
            style={{ width: "100%", height: "100%", objectFit: "fill" }}
          />
        )}
      </div>

      {/* TOP-CENTER HORIZONTAL BIO-TELEMETRY RIBBON */}
      {hasActiveMedia && (
        <div
          style={{
            position: "absolute",
            top: "14px",
            left: "50%",
            transform: "translateX(-50%)",
            zIndex: 30,
            display: "flex",
            alignItems: "center",
            gap: "16px",
            background: "rgba(6, 12, 24, 0.36)",
            backdropFilter: "blur(8px)",
            border: `1px solid ${isAlert ? "rgba(244, 63, 94, 0.65)" : "rgba(56, 189, 248, 0.32)"}`,
            borderRadius: "999px",
            padding: "8px 20px",
            boxShadow: isAlert ? "0 0 25px rgba(244, 63, 94, 0.35)" : "0 8px 30px rgba(0, 0, 0, 0.4)",
            textShadow: "0 1px 4px rgba(0,0,0,0.95)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <div
              style={{
                width: "38px",
                height: "38px",
                borderRadius: "50%",
                border: `3px solid ${isAlert ? "#fb7185" : "#38bdf8"}`,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "0.75rem",
                fontWeight: "900",
                color: isAlert ? "#fb7185" : "#38bdf8",
              }}
            >
              {riskPct}%
            </div>
            <div>
              <div style={{ fontSize: "0.62rem", color: "#94a3b8", fontWeight: "700" }}>FALL RISK</div>
              <div style={{ fontSize: "0.8rem", fontWeight: "800", color: isAlert ? "#fb7185" : "#38bdf8" }}>
                {isAlert ? "FALL ALERT (>50%)" : "MONITORING"}
              </div>
            </div>
          </div>

          {showRibbon && (
            <>
              <div style={{ width: "1px", height: "26px", background: "rgba(255,255,255,0.15)" }} />
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: "0.6rem", color: "#94a3b8", fontWeight: "700" }}>SUBJECTS</div>
                <div style={{ fontSize: "1.05rem", fontWeight: "900", color: "#f8fafc" }}>{peopleCurrent}</div>
              </div>
              <div style={{ width: "1px", height: "26px", background: "rgba(255,255,255,0.15)" }} />
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: "0.6rem", color: "#94a3b8", fontWeight: "700" }}>PEAK</div>
                <div style={{ fontSize: "1.05rem", fontWeight: "900", color: "#7dd3fc" }}>{peoplePeak}</div>
              </div>
              <div style={{ width: "1px", height: "26px", background: "rgba(255,255,255,0.15)" }} />
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: "0.6rem", color: "#94a3b8", fontWeight: "700" }}>INCIDENTS</div>
                <div style={{ fontSize: "1.05rem", fontWeight: "900", color: alertCount > 0 ? "#fb7185" : "#f8fafc" }}>
                  {alertCount}
                </div>
              </div>
            </>
          )}

          {!cleanRecordMode && (
            <button
              onClick={() => setShowRibbon(!showRibbon)}
              style={{
                background: "rgba(255,255,255,0.1)",
                border: "none",
                color: "#e2e8f0",
                borderRadius: "999px",
                padding: "4px 9px",
                fontSize: "0.68rem",
                cursor: "pointer",
              }}
            >
              {showRibbon ? "Compact" : "Expand"}
            </button>
          )}
        </div>
      )}

      {/* BOTTOM-LEFT INCIDENT TICKER */}
      {events.length > 0 && (
        <div
          style={{
            position: "absolute",
            bottom: cleanRecordMode ? "20px" : "74px",
            left: "20px",
            zIndex: 30,
            width: "260px",
            display: "flex",
            flexDirection: "column",
            gap: "6px",
          }}
        >
          <div style={{ fontSize: "0.65rem", fontWeight: "800", color: "#fda4af", letterSpacing: "0.8px", textShadow: "0 1px 3px #000" }}>
            🚨 FALL ALERTS (&gt;50% RISK)
          </div>
          {events.slice(-3).reverse().map((ev, idx) => (
            <div
              key={idx}
              style={{
                background: "rgba(136, 19, 55, 0.55)",
                backdropFilter: "blur(8px)",
                borderLeft: "4px solid #fb7185",
                borderRadius: "8px",
                padding: "7px 12px",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                fontSize: "0.75rem",
              }}
            >
              <span>
                <strong>{ev.person_id}</strong> • {formatTime(ev.time_sec)}
              </span>
              <span style={{ fontWeight: "800", color: "#fecdd3" }}>{Math.round(ev.confidence * 100)}%</span>
            </div>
          ))}
        </div>
      )}

      {/* BOTTOM-RIGHT CONTROL PILL (HIDDEN IN SCREEN-RECORD MODE — PRESS 'H' TO TOGGLE) */}
      {!cleanRecordMode && (
        <div
          style={{
            position: "absolute",
            bottom: "18px",
            right: "20px",
            zIndex: 30,
            display: "flex",
            alignItems: "center",
            gap: "8px",
            background: "rgba(6, 12, 24, 0.72)",
            backdropFilter: "blur(10px)",
            border: "1px solid rgba(56, 189, 248, 0.25)",
            padding: "7px 14px",
            borderRadius: "999px",
          }}
        >
          <label
            style={{
              background: "rgba(56, 189, 248, 0.16)",
              color: "#7dd3fc",
              padding: "5px 12px",
              borderRadius: "999px",
              fontSize: "0.74rem",
              fontWeight: "700",
              cursor: "pointer",
            }}
          >
            📁 {selectedFile ? "New Video" : "Upload"}
            <input
              type="file"
              accept="video/*"
              onChange={(e) => handleFileUploadAndStream(e.target.files[0])}
              hidden
            />
          </label>

          {hasActiveMedia && (
            <button
              onClick={() => setCleanRecordMode(true)}
              style={{
                background: "rgba(16, 185, 129, 0.2)",
                color: "#6ee7b7",
                border: "1px solid rgba(16, 185, 129, 0.4)",
                padding: "5px 11px",
                borderRadius: "999px",
                fontSize: "0.74rem",
                fontWeight: "700",
                cursor: "pointer",
              }}
              title="Hides bottom controls for clean screen recording (Press H to restore)"
            >
              🎥 Record Mode
            </button>
          )}

          {smoothVideoUrl && (
            <a
              href={smoothVideoUrl}
              download="FallGuard_Smooth_Demo.mp4"
              style={{
                background: "rgba(56, 189, 248, 0.2)",
                color: "#38bdf8",
                padding: "5px 11px",
                borderRadius: "999px",
                fontSize: "0.74rem",
                fontWeight: "700",
                textDecoration: "none",
              }}
            >
              ⬇ MP4
            </a>
          )}

          {sessionId && (
            <a
              href={`http://127.0.0.1:8000/api/sessions/${sessionId}/events.csv`}
              style={{
                background: "rgba(255,255,255,0.08)",
                color: "#e2e8f0",
                padding: "5px 11px",
                borderRadius: "999px",
                fontSize: "0.74rem",
                fontWeight: "700",
                textDecoration: "none",
              }}
            >
              📥 CSV
            </a>
          )}

          {hasActiveMedia && (
            <button
              onClick={stopActiveSession}
              style={{
                background: "rgba(244, 63, 94, 0.22)",
                color: "#fda4af",
                border: "none",
                padding: "5px 11px",
                borderRadius: "999px",
                fontSize: "0.74rem",
                fontWeight: "700",
                cursor: "pointer",
              }}
            >
              ■ Clear
            </button>
          )}

          <button
            onClick={() => {
              stopActiveSession();
              setIsAuthenticated(false);
            }}
            style={{
              background: "transparent",
              color: "#94a3b8",
              border: "1px solid rgba(255,255,255,0.15)",
              padding: "5px 10px",
              borderRadius: "999px",
              fontSize: "0.72rem",
              cursor: "pointer",
            }}
          >
            Exit
          </button>
        </div>
      )}

      {error && (
        <div
          style={{
            position: "absolute",
            bottom: "70px",
            right: "20px",
            zIndex: 40,
            background: "rgba(190, 18, 60, 0.9)",
            color: "#fff",
            padding: "8px 14px",
            borderRadius: "10px",
            fontSize: "0.78rem",
          }}
        >
          {error}
        </div>
      )}
    </div>
  );
}

export default App;