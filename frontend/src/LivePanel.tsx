import { useEffect, useState } from 'react'
import {
  type ClassifyMode,
  type LiveStatus,
  getLiveStatus,
  liveStreamUrl,
  startLive,
  stopLive,
} from './api'

const POLL_MS = 500

export default function LivePanel() {
  const [status, setStatus] = useState<LiveStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  // Changing the nonce forces the <img> to reconnect to the MJPEG stream.
  const [streamNonce, setStreamNonce] = useState(0)

  const [camera, setCamera] = useState(0)
  const [minArea, setMinArea] = useState(500)
  const [classify, setClassify] = useState<ClassifyMode>('motion')
  const [classifyInterval, setClassifyInterval] = useState(1)

  const running = status?.running ?? false

  // Poll status: always on mount (to pick up a session already running), then while running.
  useEffect(() => {
    let cancelled = false
    const tick = () =>
      getLiveStatus()
        .then((s) => {
          if (cancelled) return
          setStatus(s)
          // Show the settings of a session that is already running (e.g. started elsewhere).
          if (s.running) {
            if (s.camera != null) setCamera(s.camera)
            if (s.min_area != null) setMinArea(s.min_area)
            if (s.classify != null) setClassify(s.classify)
            if (s.classify_interval != null) setClassifyInterval(s.classify_interval)
          }
        })
        .catch((e: Error) => !cancelled && setError(e.message))
    tick()
    if (!running) return () => void (cancelled = true)
    const id = setInterval(tick, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [running])

  async function onStart() {
    setBusy(true)
    setError(null)
    try {
      setStatus(await startLive({ camera, minArea, classify, classifyInterval }))
      setStreamNonce(Date.now())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function onStop() {
    setBusy(true)
    setError(null)
    try {
      setStatus(await stopLive())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel">
      <h2>Live camera</h2>

      <div className="controls">
        <label>
          Camera
          <input type="number" min={0} value={camera} disabled={running}
            onChange={(e) => setCamera(Number(e.target.value))} />
        </label>
        <label>
          Min area (px)
          <input type="number" min={1} value={minArea} disabled={running}
            onChange={(e) => setMinArea(Number(e.target.value))} />
        </label>
        <label>
          Classify
          <select value={classify} disabled={running}
            onChange={(e) => setClassify(e.target.value as ClassifyMode)}>
            <option value="motion">On motion</option>
            <option value="always">Always</option>
            <option value="off">Off</option>
          </select>
        </label>
        <label>
          Interval (s)
          <input type="number" min={0} step={0.5} value={classifyInterval}
            disabled={running || classify === 'off'}
            onChange={(e) => setClassifyInterval(Number(e.target.value))} />
        </label>
        {running ? (
          <button onClick={onStop} disabled={busy}>Stop</button>
        ) : (
          <button className="primary" onClick={onStart} disabled={busy}>Start</button>
        )}
      </div>

      {error && <p className="error">{error}</p>}
      {status?.error && <p className="error">{status.error}</p>}

      <div className="feed">
        {running ? (
          <img src={liveStreamUrl(streamNonce)} alt="Live camera feed" />
        ) : (
          <div className="placeholder">Camera is off</div>
        )}
      </div>

      {status && running && (
        <div className="status">
          <span className={`badge ${status.motion ? 'on' : ''}`}>
            {status.motion ? 'Motion' : 'No motion'}
          </span>
          <span>Frames: {status.frames_processed}</span>
          {status.last_motion_at && (
            <span>Last motion: {new Date(status.last_motion_at * 1000).toLocaleTimeString()}</span>
          )}
        </div>
      )}

      {running && status && status.predictions.length > 0 && (
        <table className="predictions">
          <thead>
            <tr><th>Label</th><th>Score</th></tr>
          </thead>
          <tbody>
            {status.predictions.map((p) => (
              <tr key={p.label}>
                <td>{p.label}</td>
                <td>
                  <div className="bar"><div style={{ width: `${p.score * 100}%` }} /></div>
                  {(p.score * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
