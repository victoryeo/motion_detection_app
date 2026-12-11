import { useEffect, useState } from 'react'
import { type ImageResult, analyzeImage } from './api'

// Sample photos served from public/samples (credits in public/samples/CREDITS.md).
const SAMPLES = [
  { name: 'smiling', label: 'Smiling sample' },
  { name: 'angry', label: 'Angry sample' },
]

// The model calls a smile "happy"; say "smiling" so it matches the live notice.
const displayLabel = (label: string) => (label === 'happy' ? 'happy (smiling)' : label)

export default function ImagePanel() {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [result, setResult] = useState<ImageResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  // Release the object URL for the local preview when it is replaced or on unmount.
  useEffect(() => () => void (previewUrl && URL.revokeObjectURL(previewUrl)), [previewUrl])

  async function analyze(file: File) {
    setPreviewUrl(URL.createObjectURL(file))
    setResult(null)
    setError(null)
    setBusy(true)
    try {
      setResult(await analyzeImage(file))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function loadSample(name: string) {
    setError(null)
    try {
      const res = await fetch(`/samples/${name}.jpg`)
      if (!res.ok) throw new Error(`Could not load sample (${res.status})`)
      const blob = await res.blob()
      await analyze(new File([blob], `${name}.jpg`, { type: blob.type }))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <section className="panel">
      <h2>Upload image</h2>

      <div className="controls">
        <label className="file">
          Image file
          <input type="file" accept="image/*" disabled={busy}
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) void analyze(file)
              e.target.value = '' // allow picking the same file again
            }} />
        </label>
        {SAMPLES.map((s) => (
          <button key={s.name} onClick={() => loadSample(s.name)} disabled={busy}>
            {s.label}
          </button>
        ))}
        {busy && <span className="muted">Analyzing…</span>}
      </div>

      {error && <p className="error">{error}</p>}

      {previewUrl && (
        <div className="image-preview">
          <img src={previewUrl} alt="Uploaded" />
          {result?.faces.map((f, i) => (
            <div key={i} className={`face-box ${f.expression.label}`}
              style={{
                left: `${(f.box.x / result.width) * 100}%`,
                top: `${(f.box.y / result.height) * 100}%`,
                width: `${(f.box.w / result.width) * 100}%`,
                height: `${(f.box.h / result.height) * 100}%`,
              }}>
              <span>
                {i + 1}: {displayLabel(f.expression.label)}{' '}
                {(f.expression.score * 100).toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      )}

      {result && result.faces.length === 0 && (
        <p className="muted">No face found in this image.</p>
      )}

      {result?.faces.map((f, i) => (
        <table key={i} className="predictions">
          <thead>
            <tr>
              <th>Face {i + 1} expression</th>
              <th>Probability</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(f.probabilities).slice(0, 3).map(([label, p]) => (
              <tr key={label}>
                <td>{displayLabel(label)}</td>
                <td>
                  <div className="bar"><div style={{ width: `${p * 100}%` }} /></div>
                  {(p * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ))}
    </section>
  )
}
