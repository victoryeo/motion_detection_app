import { useEffect, useRef, useState } from 'react'
import { type DetectResult, detectMotion } from './api'

export default function UploadPanel() {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [minArea, setMinArea] = useState(500)
  const [sampleEvery, setSampleEvery] = useState(1)
  const [result, setResult] = useState<DetectResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)

  // Release the object URL for the local preview when it is replaced or on unmount.
  useEffect(() => () => void (previewUrl && URL.revokeObjectURL(previewUrl)), [previewUrl])

  function onFileChange(next: File | null) {
    setFile(next)
    setPreviewUrl(next ? URL.createObjectURL(next) : null)
    setResult(null)
    setError(null)
  }

  async function onUpload() {
    if (!file) return
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await detectMotion(file, minArea, sampleEvery))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function seek(t: number | null) {
    if (t == null || !videoRef.current) return
    videoRef.current.currentTime = t
    videoRef.current.pause()
  }

  return (
    <section className="panel">
      <h2>Upload video</h2>

      <div className="controls">
        <label className="file">
          Video file
          <input type="file" accept="video/*"
            onChange={(e) => onFileChange(e.target.files?.[0] ?? null)} />
        </label>
        <label>
          Min area (px)
          <input type="number" min={1} value={minArea}
            onChange={(e) => setMinArea(Number(e.target.value))} />
        </label>
        <label>
          Every Nth frame
          <input type="number" min={1} value={sampleEvery}
            onChange={(e) => setSampleEvery(Number(e.target.value))} />
        </label>
        <button className="primary" onClick={onUpload} disabled={!file || busy}>
          {busy ? 'Analyzing…' : 'Upload & detect'}
        </button>
      </div>

      {error && <p className="error">{error}</p>}

      {previewUrl && (
        <div className="feed">
          <video ref={videoRef} src={previewUrl} controls />
        </div>
      )}

      {result && (
        <>
          <div className="status">
            <span className={`badge ${result.motion_detected ? 'on' : ''}`}>
              {result.motion_detected ? 'Motion detected' : 'No motion'}
            </span>
            <span>Frames analyzed: {result.frames_analyzed}</span>
            <span>Motion frames: {result.motion_frames}</span>
          </div>

          {result.events.length > 0 && (
            <div className="events">
              <table>
                <thead>
                  <tr><th>Frame</th><th>Time</th><th>Regions</th></tr>
                </thead>
                <tbody>
                  {result.events.map((ev) => (
                    <tr key={ev.frame} onClick={() => seek(ev.time_s)}
                      className={ev.time_s != null ? 'clickable' : ''}
                      title={ev.time_s != null ? 'Jump to this time' : undefined}>
                      <td>{ev.frame}</td>
                      <td>{ev.time_s != null ? `${ev.time_s.toFixed(2)}s` : '–'}</td>
                      <td>{ev.boxes.length}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  )
}
