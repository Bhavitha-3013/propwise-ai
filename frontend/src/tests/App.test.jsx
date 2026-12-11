import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from '../App.jsx'
import AssessBadge from '../components/AssessBadge.jsx'

// Fake API answers, shaped like the real backend's
const RESPONSES = {
  '/health': { status: 'ok', model: 'Stacking ensemble' },
  '/api/v1/meta': { zipcodes: [{ zipcode: '98052', median_price: 615000, sales: 400 }], segments: [] },
  '/api/v1/predict': {
    predicted_price: 624700, price_range_90: [486000, 737000], price_per_sqft: 312.4,
    segment: 'Affordable outer suburbs', note: 'Estimated in 2014-15 prices.',
    zone: { zone_id: 27, median_price_per_sqft: 306, value_rank: 6, n_zones: 30 },
  },
  '/api/v1/explain': {
    predicted_price: 624700, baseline_price: 462600,
    effects: [{ feature: 'Zip code (neighbourhood)', effect_pct: 10.5 }, { feature: 'Condition', effect_pct: -2.1 }],
  },
  '/api/v1/assess': {
    verdict: 'fair', label: 'Fair, below estimate', asking_price: 560000, predicted_price: 624700,
    price_range_90: [486000, 737000], difference_pct: -10.4, message: 'The asking price is inside the 90% range.',
  },
}

beforeEach(() => {
  localStorage.clear()
  vi.stubGlobal('fetch', vi.fn(async (url) => {
    const path = Object.keys(RESPONSES).find((p) => url.startsWith(p))
    return { ok: true, status: 200, json: async () => RESPONSES[path] }
  }))
})
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

describe('App', () => {
  it('connects to the API and estimates the example house', async () => {
    render(<App />)
    expect(await screen.findByText('API connected')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }))  // the app opens on Home
    fireEvent.click(await screen.findByRole('button', { name: 'Estimate price' }))
    expect(await screen.findByTestId('predicted-price')).toHaveTextContent('$624,700')
    expect(screen.getByText('Affordable outer suburbs')).toBeInTheDocument()
    expect(screen.getByText('Why this price?')).toBeInTheDocument()

    // check an asking price
    fireEvent.change(screen.getByLabelText('Asking price'), { target: { value: '560000' } })
    fireEvent.click(screen.getByRole('button', { name: 'Check' }))
    expect(await screen.findByTestId('assess-badge')).toHaveTextContent('Fair, below estimate')
  })

  it('shows a clear message when the backend is down', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    render(<App />)
    expect(await screen.findByText('API not reachable')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('uvicorn backend.app.main:app')
  })

  it('shows validation errors from the API', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url) => (url.startsWith('/api/v1/predict')
      ? { ok: false, status: 422, json: async () => ({ detail: [{ loc: ['body', 'zipcode'], msg: 'Value error, 12345 is not a King County zip code' }] }) }
      : { ok: true, status: 200, json: async () => RESPONSES[Object.keys(RESPONSES).find((p) => url.startsWith(p))] })))
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }))  // the app opens on Home
    fireEvent.click(await screen.findByRole('button', { name: 'Estimate price' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('zipcode: 12345 is not a King County zip code')
  })
})

describe('AssessBadge', () => {
  it('never relies on colour alone: icon + text label', () => {
    render(<AssessBadge verdict="over_priced" label="Over-priced" />)
    const badge = screen.getByTestId('assess-badge')
    expect(badge).toHaveTextContent('↑')
    expect(badge).toHaveTextContent('Over-priced')
  })
})
