import { useState } from 'react'
import { api } from '../api.js'
import { money, moneyShort, signedPct } from '../format.js'
import HouseForm from '../components/HouseForm.jsx'
import PriceRange from '../components/PriceRange.jsx'
import AssessBadge from '../components/AssessBadge.jsx'
import ShapChart from '../components/ShapChart.jsx'

export default function EstimatePage({ house, setHouse, meta, result, setResult, onAddToCompare }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [asking, setAsking] = useState('')
  const [assessment, setAssessment] = useState(null)
  const [label, setLabel] = useState('')

  async function estimate() {
    setBusy(true); setError(null); setAssessment(null)
    try {
      const [prediction, explanation] = await Promise.all([api.predict(house), api.explain(house, 8)])
      setResult({ house, prediction, explanation })
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function checkAsking(e) {
    e.preventDefault()
    setError(null)
    try {
      setAssessment(await api.assess(result.house, Number(asking)))
    } catch (err) {
      setError(err.message)
    }
  }

  const p = result?.prediction
  return (
    <>
      <div className="page-head">
        <h1>Estimate a house price</h1>
        <p className="muted">Enter the details you know. Location details are filled in from the zip code.</p>
      </div>
      <div className="grid-2">
        <div className="card">
          <h2>House details</h2>
          <HouseForm house={house} onChange={setHouse} zipcodes={meta?.zipcodes} onSubmit={estimate} busy={busy} />
        </div>

        <div className="stack">
          {error && <div className="error" role="alert">{error}</div>}
          {!p && !error && (
            <div className="empty">Fill in the form and press <b>Estimate price</b>. The example house is already filled in.</div>
          )}
          {p && (
            <>
              <div className="card">
                <div className="hero">
                  <span className="muted small">Estimated price · zip {result.house.zipcode}</span>
                  <span className="value tabular" data-testid="predicted-price">{money(p.predicted_price)}</span>
                  <span className="muted">
                    90% likely between <b>{moneyShort(p.price_range_90[0])}</b> and <b>{moneyShort(p.price_range_90[1])}</b>
                  </span>
                </div>
                <PriceRange low={p.price_range_90[0]} high={p.price_range_90[1]} predicted={p.predicted_price}
                  asking={assessment?.asking_price} />
                <div className="facts">
                  <div className="fact"><span className="label">Price per sq ft</span><span className="v tabular">${p.price_per_sqft.toFixed(0)}</span></div>
                  <div className="fact"><span className="label">Market segment</span><span className="v">{p.segment}</span></div>
                  <div className="fact"><span className="label">Price zone</span>
                    <span className="v">#{p.zone.value_rank} of {p.zone.n_zones} <span className="muted small">(1 = priciest)</span></span></div>
                  <div className="fact"><span className="label">Zone median $/sq ft</span><span className="v tabular">${p.zone.median_price_per_sqft.toFixed(0)}</span></div>
                </div>
                <p className="note">{p.note}</p>
              </div>

              <div className="card">
                <div className="card-head">
                  <h2>Is the asking price fair?</h2>
                  <p className="muted small">Compares a listing price with the estimate and its 90% range.</p>
                </div>
                <form className="btn-row" onSubmit={checkAsking}>
                  <input type="number" min={10001} step="any" placeholder="Asking price, e.g. 650000" required
                    value={asking} onChange={(e) => setAsking(e.target.value)} style={{ maxWidth: 260 }} aria-label="Asking price" />
                  <button className="btn secondary" type="submit">Check</button>
                </form>
                {assessment && (
                  <div style={{ display: 'grid', gap: 8 }}>
                    <div className="btn-row">
                      <AssessBadge verdict={assessment.verdict} label={assessment.label} />
                      <span className="muted tabular">{signedPct(assessment.difference_pct)} vs estimate</span>
                    </div>
                    <p>{assessment.message}</p>
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-head">
                  <h2>Why this price?</h2>
                  <p className="muted small">The features that moved this estimate the most.</p>
                </div>
                <ShapChart effects={result.explanation.effects} baseline={result.explanation.baseline_price}
                  predicted={result.explanation.predicted_price} />
              </div>

              <div className="card">
                <h2>Compare it</h2>
                <form className="btn-row" onSubmit={(e) => { e.preventDefault(); onAddToCompare(label.trim() || `${result.house.sqft_living} sq ft in ${result.house.zipcode}`, result.house); setLabel('') }}>
                  <input placeholder="Name, e.g. Redmond 3-bed" maxLength={60} value={label}
                    onChange={(e) => setLabel(e.target.value)} style={{ maxWidth: 260 }} aria-label="Comparison label" />
                  <button className="btn secondary" type="submit">Add to comparison</button>
                </form>
              </div>
            </>
          )}
        </div>
      </div>
    </>
  )
}
