// Thin client for the FastAPI backend. Requests go through the Vite proxy at /api.
export const API = '/api'

export type Box = { x: number; y: number; w: number; h: number }
export type Prediction = { label: string; score: number }
export type ClassifyMode = 'off' | 'motion' | 'always'

export type LiveStatus = {
  running: boolean
  camera: number | null
  min_area: number | null
  classify: ClassifyMode | null
  classify_interval: number | null
  drowsiness: boolean | null
  doze_seconds: number | null
  drowsy: boolean
  anger: boolean | null
  angry_seconds: number | null
  angry: boolean
  angry_score: number
  smile: boolean | null
  smile_seconds: number | null
  smiling: boolean
  smile_score: number
  expression: Prediction | null
  eyes_open: boolean | null
  eyes_closed_s: number
  frames_processed: number
  motion: boolean
  boxes: Box[]
  last_motion_at: number | null
  predictions: Prediction[]
  predicted_at: number | null
  error: string | null
}

export type MotionEvent = { frame: number; time_s: number | null; boxes: Box[] }

export type DetectResult = {
  frames_analyzed: number
  motion_frames: number
  motion_detected: boolean
  events: MotionEvent[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, init)
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    const detail = body?.detail
    const message =
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg: string }) => d.msg).join('; ')
          : `Request failed (${res.status})`
    throw new Error(message)
  }
  return body as T
}

export const getLiveStatus = () => request<LiveStatus>('/live/status')

export function startLive(opts: {
  camera: number
  minArea: number
  classify: ClassifyMode
  classifyInterval: number
  drowsiness: boolean
  dozeSeconds: number
  anger: boolean
  angrySeconds: number
  smile: boolean
  smileSeconds: number
}) {
  const q = new URLSearchParams({
    camera: String(opts.camera),
    min_area: String(opts.minArea),
    classify: opts.classify,
    classify_interval: String(opts.classifyInterval),
    drowsiness: String(opts.drowsiness),
    doze_seconds: String(opts.dozeSeconds),
    anger: String(opts.anger),
    angry_seconds: String(opts.angrySeconds),
    smile: String(opts.smile),
    smile_seconds: String(opts.smileSeconds),
  })
  return request<LiveStatus>(`/live/start?${q}`, { method: 'POST' })
}

export const stopLive = () => request<LiveStatus>('/live/stop', { method: 'POST' })

// Server-sent events: "state" on connect, then "drowsy" / "awake", "angry" / "calm"
// and "smiling" / "not_smiling".
export const liveEventsUrl = `${API}/live/events`

export type DrowsyEvent = { id: number; type: 'drowsy'; time: number; eyes_closed_s: number }
export type AngryEvent = { id: number; type: 'angry'; time: number; angry_score: number }

export const liveStreamUrl = (nonce: number) => `${API}/live/stream?n=${nonce}`

export function detectMotion(file: File, minArea: number, sampleEvery: number) {
  const form = new FormData()
  form.append('file', file)
  const q = new URLSearchParams({ min_area: String(minArea), sample_every: String(sampleEvery) })
  return request<DetectResult>(`/detect-motion?${q}`, { method: 'POST', body: form })
}

export type FaceResult = {
  box: Box
  face_score: number
  expression: Prediction
  probabilities: Record<string, number>
}

export type ImageResult = { width: number; height: number; faces: FaceResult[] }

export function analyzeImage(file: File) {
  const form = new FormData()
  form.append('file', file)
  return request<ImageResult>('/analyze-image', { method: 'POST', body: form })
}
