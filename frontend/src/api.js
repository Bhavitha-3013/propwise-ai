// All calls to the FastAPI backend live here, so the pages never deal with fetch details.
// In development Vite forwards /api to http://127.0.0.1:8000 (see vite.config.js).
// For the deployed site, set VITE_API_URL to the backend's address (e.g. https://propwise-api.onrender.com).
const BASE = (import.meta.env.VITE_API_URL ?? '').trim().replace(/\/+$/, '')

export class ApiError extends Error {}

// True on the deployed site, where the free backend sleeps when unused and needs a minute to wake up
export const IS_REMOTE = Boolean(BASE)

// FastAPI validation errors (422) come as a list: [{loc: ["body","grade"], msg: "..."}]
export function readableError(status, body) {
  const d = body?.detail
  if (Array.isArray(d)) {
    return d
      .map((e) => {
        const field = (e.loc ?? []).filter((x) => x !== 'body' && x !== 'house' && typeof x === 'string').join(' > ')
        const msg = String(e.msg ?? '').replace(/^Value error, /, '')
        return field ? `${field}: ${msg}` : msg
      })
      .join('; ')
  }
  if (typeof d === 'string') return d
  return `Request failed (HTTP ${status})`
}

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(BASE + path, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    })
  } catch {
    throw new ApiError(BASE
      ? 'Cannot reach the PropWise API. The free server sleeps when unused and takes about a minute to wake up, so please try again shortly.'
      : 'Cannot reach the PropWise API. Is the backend running (uvicorn backend.app.main:app)?')
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) throw new ApiError(readableError(res.status, body))
  return body
}

const post = (path, data) => request(path, { method: 'POST', body: JSON.stringify(data) })

export const api = {
  health: () => request('/health'),
  meta: () => request('/api/v1/meta'),
  metrics: () => request('/api/v1/metrics'),
  mapData: () => request('/api/v1/map'),
  evaluation: () => request('/api/v1/evaluation'),
  predict: (house) => post('/api/v1/predict', house),
  explain: (house, top = 8) => post(`/api/v1/explain?top=${top}`, house),
  assess: (house, askingPrice) => post('/api/v1/assess', { house, asking_price: askingPrice }),
  compare: (houses) => post('/api/v1/compare', { houses }),
}
