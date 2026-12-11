import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from '../App.jsx'
import AssessBadge from '../components/AssessBadge.jsx'
import { rowStats } from '../pages/ComparePage.jsx'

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
  '/api/v1/compare': {
    results: [
      { label: 'Redmond (example)', predicted_price: 624700, price_range_90: [486000, 737000], price_per_sqft: 312.4, segment: 'Upscale suburban', top_effects: [{ feature: 'Zip code (neighbourhood)', effect_pct: 10.5 }] },
      { label: 'Same house in Kent', predicted_price: 329400, price_range_90: [258000, 383000], price_per_sqft: 164.7, segment: 'Affordable outer suburbs', top_effects: [{ feature: 'Location', effect_pct: -24 }] },
      { label: 'Same house in Seattle', predicted_price: 763500, price_range_90: [527000, 951000], price_per_sqft: 381.8, segment: 'Classic city homes', top_effects: [] },
      { label: 'Bigger, better build', predicted_price: 899200, price_range_90: [680000, 1050000], price_per_sqft: 281, segment: 'Upscale suburban', top_effects: [] },
    ],
    cheapest: 'Same house in Kent', most_expensive: 'Bigger, better build',
  },
  '/api/v1/metrics': {
    model: 'Stacking ensemble', trained_at: '2026-12-11T16:01:40+00:00', train_rows: 17289, test_rows: 4324,
    test_metrics: { MAE: 58525.5, RMSE: 101461.4, R2: 0.9263, MAPE: 10.97, MedAE: 34418.6 },
    cv_metrics: { MAE: 58897.5, RMSE: 110307.4, R2: 0.9085, MAPE: 11.11, MedAE: 34144.8 },
    stack_weights: { Ridge: 0.085 }, model_comparison_cv: [{ model: 'Stacking ensemble', MAPE: 11.11, MAE: 58897, RMSE: 110307, R2: 0.9085 }],
  },
  '/api/v1/evaluation': {
    n: 4324, metrics: { R2: 0.9263, MAE: 58526, RMSE: 101461, MAPE: 10.97, MedAE: 34419, within_10_pct: 61.6, within_20_pct: 86.1 },
    residual_mean: -5885, residual_median_pct: -0.65,
    residual_hist_pct: [{ from: -5, to: 0, count: 2000 }, { from: 0, to: 5, count: 2324 }],
    residual_hist_usd: [{ from: -25000, to: 0, count: 2000 }, { from: 0, to: 25000, count: 2324 }],
    residual_tails_usd: { below: 0, above: 0 },
    by_price_band: [{ low: 78000, high: 300000, houses: 882, MAPE: 15.67, MAE: 33767, bias_pct: 9.1 }],
    scatter: [{ actual: 510000, predicted: 503900, error_pct: -1.2 }], scatter_n: 1,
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
    expect(screen.getAllByText('Affordable outer suburbs').length).toBeGreaterThan(0)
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

describe('Compare page', () => {
  it('loads the example set, prices it and can hide identical rows', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Compare' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Load example comparison' }))
    expect((await screen.findAllByText('$329,400')).length).toBeGreaterThan(0)
    expect(screen.getAllByText('Lowest price').length).toBeGreaterThan(0)
    expect(screen.getByText('Lot size')).toBeInTheDocument()
    fireEvent.click(screen.getByLabelText('Show differences only'))
    expect(screen.queryByText('Lot size')).not.toBeInTheDocument()   // same for every house
    expect(screen.getByRole('rowheader', { name: /Living area/ })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Remove Bigger, better build' }))
    expect(await screen.findByText('3 of 5 properties')).toBeInTheDocument()
  })

  it('highlights only values that stand out', () => {
    expect(rowStats([2000, 2000, 3200], 'high')).toEqual({ differs: true, best: 3200, worst: null })
    expect(rowStats([3, 3], 'high')).toEqual({ differs: false, best: null, worst: null })
    expect(rowStats([312, 165, 374], 'low')).toEqual({ differs: true, best: 165, worst: 374 })
  })
})

describe('Model performance page', () => {
  it('shows the real test-set metrics', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Model Performance' }))
    expect((await screen.findAllByText('0.926')).length).toBeGreaterThan(0)
    expect(screen.getAllByText('$58,526').length).toBeGreaterThan(0)
    expect(await screen.findByText('Actual vs predicted price')).toBeInTheDocument()
    expect(screen.getByText('Residual distribution')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Dollars' }))
    expect(screen.getByRole('tab', { name: 'Dollars' })).toHaveAttribute('aria-selected', 'true')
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
