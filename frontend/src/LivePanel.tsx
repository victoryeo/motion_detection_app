import { useEffect, useState } from 'react'
import {
  type ClassifyMode,
  type LiveStatus,
  type AngryEvent,
  type DrowsyEvent,
  getLiveStatus,
  liveEventsUrl,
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
  const [drowsiness, setDrowsiness] = useState(true)
  const [dozeSeconds, setDozeSeconds] = useState(2)
  const [anger, setAnger] = useState(true)
  const [angrySeconds, setAngrySeconds] = useState(1)
  const [smile, setSmile] = useState(true)
  const [smileSeconds, setSmileSeconds] = useState(1)

  // Set by server-sent "drowsy" events, cleared by "awake".
  const [drowsySince, setDrowsySince] = useState<number | null>(null)
  // Set by server-sent "angry" events, cleared by "calm".
  const [angrySince, setAngrySince] = useState<number | null>(null)
  // Set by server-sent "smiling" events, cleared by "not_smiling".
  const [smilingSince, setSmilingSince] = useState<number | null>(null)
  const [sseConnected, setSseConnected] = useState(false)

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
            if (s.drowsiness != null) setDrowsiness(s.drowsiness)
            if (s.doze_seconds != null) setDozeSeconds(s.doze_seconds)
            if (s.anger != null) setAnger(s.anger)
            if (s.angry_seconds != null) setAngrySeconds(s.angry_seconds)
            if (s.smile != null) setSmile(s.smile)
            if (s.smile_seconds != null) setSmileSeconds(s.smile_seconds)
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

  // One SSE connection for the page's lifetime; EventSource reconnects by itself.
  useEffect(() => {
    const es = new EventSource(liveEventsUrl)
    es.onopen = () => setSseConnected(true)
    es.onerror = () => setSseConnected(false)
    es.addEventListener('state', (e) => {
      const s = JSON.parse((e as MessageEvent).data) as {
        drowsy: boolean
        angry: boolean
        smiling: boolean
      }
      setDrowsySince(s.drowsy ? Date.now() / 1000 : null)
      setAngrySince(s.angry ? Date.now() / 1000 : null)
      setSmilingSince(s.smiling ? Date.now() / 1000 : null)
    })
    es.addEventListener('drowsy', (e) => {
      const ev = JSON.parse((e as MessageEvent).data) as DrowsyEvent
      setDrowsySince(ev.time - ev.eyes_closed_s)
    })
    es.addEventListener('awake', () => setDrowsySince(null))
    es.addEventListener('angry', (e) => {
      const ev = JSON.parse((e as MessageEvent).data) as AngryEvent
      setAngrySince(ev.time)
    })
    es.addEventListener('calm', () => setAngrySince(null))
    es.addEventListener('smiling', (e) => {
      const ev = JSON.parse((e as MessageEvent).data) as { time: number }
      setSmilingSince(ev.time)
    })
    es.addEventListener('not_smiling', () => setSmilingSince(null))
    return () => es.close()
  }, [])

  const showDrowsy = running && drowsySince != null
  const showAngry = running && angrySince != null
  const showSmiling = running && smilingSince != null

  async function onStart() {
    setBusy(true)
    setError(null)
    try {
      setStatus(
        await startLive({
          camera, minArea, classify, classifyInterval, drowsiness, dozeSeconds, anger, angrySeconds,
          smile, smileSeconds,
        }),
      )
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
        <div className="row-break" />
        <label className="check">
          <input type="checkbox" checked={drowsiness} disabled={running}
            onChange={(e) => setDrowsiness(e.target.checked)} />
          Doze warning
        </label>
        <label>
          Doze after (s)
          <input type="number" min={0.5} step={0.5} value={dozeSeconds}
            disabled={running || !drowsiness}
            onChange={(e) => setDozeSeconds(Number(e.target.value))} />
        </label>
        <label className="check">
          <input type="checkbox" checked={anger} disabled={running}
            onChange={(e) => setAnger(e.target.checked)} />
          Anger warning
        </label>
        <label>
          Angry after (s)
          <input type="number" min={0.5} step={0.5} value={angrySeconds}
            disabled={running || !anger}
            onChange={(e) => setAngrySeconds(Number(e.target.value))} />
        </label>
        <label className="check">
          <input type="checkbox" checked={smile} disabled={running}
            onChange={(e) => setSmile(e.target.checked)} />
          Smile notice
        </label>
        <label>
          Smile after (s)
          <input type="number" min={0.5} step={0.5} value={smileSeconds}
            disabled={running || !smile}
            onChange={(e) => setSmileSeconds(Number(e.target.value))} />
        </label>
        {running ? (
          <button onClick={onStop} disabled={busy}>Stop</button>
        ) : (
          <button className="primary" onClick={onStart} disabled={busy}>Start</button>
        )}
      </div>

      {error && <p className="error">{error}</p>}
      {status?.error && <p className="error">{status.error}</p>}

      {showDrowsy && (
        <div className="drowsy-alert" role="alert">
          <strong>⚠ Wake up!</strong> The person appears to be dozing off
          {drowsySince != null &&
            ` (eyes closed since ${new Date(drowsySince * 1000).toLocaleTimeString()})`}
          .
        </div>
      )}

      {showAngry && (
        <div className="angry-alert" role="alert">
          <strong>⚠ Anger detected!</strong> The person looks angry
          {angrySince != null && ` (since ${new Date(angrySince * 1000).toLocaleTimeString()})`}.
        </div>
      )}

      {showSmiling && (
        <div className="smile-alert" role="status">
          <strong>😊 Smile detected!</strong> The person is smiling
          {smilingSince != null && ` (since ${new Date(smilingSince * 1000).toLocaleTimeString()})`}.
        </div>
      )}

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
          {status.drowsiness && (
            <span>
              Eyes:{' '}
              {status.eyes_open == null
                ? 'no face'
                : status.eyes_open
                  ? 'open'
                  : `closed ${status.eyes_closed_s.toFixed(1)}s`}
            </span>
          )}
          {status.anger && (
            <span>
              Expression:{' '}
              {status.expression
                ? `${status.expression.label} ${(status.expression.score * 100).toFixed(0)}%`
                : 'no face'}
            </span>
          )}
          {!sseConnected && <span className="error-text">Event stream disconnected</span>}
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
