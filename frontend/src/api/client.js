import axios from 'axios'

const BASE = import.meta.env.VITE_API_URL || 'http://localhost:8080'
const WS   = import.meta.env.VITE_WS_URL  || 'ws://localhost:8080'

const api = axios.create({ baseURL: BASE, timeout: 30000 })

// ── REST endpoints ────────────────────────────────────────────────────────────

export const getStatus = () =>
  api.get('/api/status').then(r => r.data)

export const classifyImage = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post('/api/classify', fd, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }).then(r => r.data)
}

export const detectImage = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post('/api/detect', fd, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }).then(r => r.data)
}

export const pipelineImage = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post('/api/pipeline', fd, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }).then(r => r.data)
}

export const captureWebcam = () =>
  api.post('/api/webcam/capture').then(r => r.data)

export const getMetrics = () =>
  api.get('/api/metrics').then(r => r.data)

// ── WebSocket stream ──────────────────────────────────────────────────────────

export const createStream = (onFrame, onError) => {
  const ws = new WebSocket(`${WS}/ws/stream`)

  ws.onopen    = () => ws.send(JSON.stringify({ action: 'start' }))
  ws.onmessage = (e) => {
    try { onFrame(JSON.parse(e.data)) }
    catch { /* ignore malformed */ }
  }
  ws.onerror   = (e) => onError && onError(e)
  ws.onclose   = () => onError && onError({ message: 'WebSocket cerrado' })

  return {
    stop:    () => { ws.send(JSON.stringify({ action: 'stop' })); ws.close() },
    capture: () => ws.send(JSON.stringify({ action: 'capture' })),
    setSkip: (n) => ws.send(JSON.stringify({ action: 'set_skip', value: n })),
    ws,
  }
}

export const WS_URL = WS
