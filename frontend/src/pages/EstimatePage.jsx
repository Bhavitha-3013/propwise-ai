import { useState, useEffect } from 'react'
import { api } from '../api.js'
import { money, moneyShort, signedPct } from '../format.js'
import HouseForm from '../components/HouseForm.jsx'
import PriceRange from '../components/PriceRange.jsx'
import AssessBadge from '../components/AssessBadge.jsx'
import ShapChart from '../components/ShapChart.jsx'
import Icon from '../components/Icons.jsx'
import { CONDITIONS, GRADES } from '../houseOptions.js'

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

  useEffect(() => { if (!result) estimate() }, [])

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
  const h = result?.house
  const effects = result?.explanation.effects ?? []
  const ups = effects.filter((e) => e.effect_pct > 0).slice(0, 3)
  const downs = effects.filter((e) => e.effect_pct < 0).slice(0, 3)
  const widthPct = p ? ((p.price_range_90[1] - p.price_range_90[0]) / p.predicted_price) * 100 : 0

  return (
    <>
      <div className="page-head">
        <span className="kicker">Property valuation</span>
        <h1>Estimate a house price</h1>
        <p className="muted">Enter the details you know. Location details are filled in from the zip code.</p>
      </div>
      <div className="grid-2">
        <div className="card form-card">
          <div className="card-head">
            <h2>House details</h2>
            <p className="muted small">All fields feed the trained model. The example house is filled in.</p>
          </div>
          <HouseForm house={house} onChange={setHouse} zipcodes={meta?.zipcodes} onSubmit={estimate} busy={busy} />
        </div>

        <div className="stack">
          {error && <div className="error" role="alert">{error}</div>}
          {!p && !error && (
            <div className="empty">{busy ? 'Estimating the example house…' : <>Fill in the form and press <b>Estimate price</b>.</>}</div>
          )}
          {p && (
            <>
              <div className={`result-hero ${busy ? 'updating' : ''}`}>
                <div className="result-top">
                  <div className="hero">
                    <span className="result-label">Estimated market value · zip {h.zipcode}</span>
                    <span className="value tabular" data-testid="predicted-price">{money(p.predicted_price)}</span>
                    <span className="result-sub">
                      90% likely between <b>{moneyShort(p.price_range_90[0])}</b> and <b>{moneyShort(p.price_range_90[1])}</b>
                    </span>
                  </div>
                  <span className="pill"><Icon name="layers" />{p.segment}</span>
                </div>
                <PriceRange low={p.price_range_90[0]} high={p.price_range_90[1]} predicted={p.predicted_price}
                  asking={assessment?.asking_price} />
                <div className="interval-note">
                  <Icon name="target" />
                  <span>This is a calibrated 90% prediction interval: on held-out test homes, the real sale price fell inside the range about 9 times in 10. Range width here is ±{(widthPct / 2).toFixed(0)}% of the estimate.</span>
                </div>
              </div>

              <div className="metric-row">
                <div className="mini"><span className="label">Price per sq ft</span><span className="v tabular">${p.price_per_sqft.toFixed(0)}</span></div>
                <div className="mini"><span className="label">Zone median $/sq ft</span><span className="v tabular">${p.zone.median_price_per_sqft.toFixed(0)}</span></div>
                <div className="mini"><span className="label">Price zone</span><span className="v">#{p.zone.value_rank} <span className="muted small">of {p.zone.n_zones} (1 = priciest)</span></span></div>
                <div className="mini"><span className="label">Range width</span><span className="v tabular">{moneyShort(p.price_range_90[1] - p.price_range_90[0])}</span></div>
              </div>

              <div className="grid-2b">
                <div className="card">
                  <div className="card-head"><h2>Property summary</h2><p className="muted small">The house that was valued.</p></div>
                  <dl className="summary">
                    <div><dt>Zip code</dt><dd>{h.zipcode}</dd></div>
                    <div><dt>Market segment</dt><dd>{p.segment}</dd></div>
                    <div><dt>Living area</dt><dd>{Number(h.sqft_living).toLocaleString('en-US')} sq ft</dd></div>
                    <div><dt>Lot size</dt><dd>{Number(h.sqft_lot).toLocaleString('en-US')} sq ft</dd></div>
                    <div><dt>Bedrooms / baths</dt><dd>{h.bedrooms} / {Math.round(h.bathrooms)}</dd></div>
                    <div><dt>Floors</dt><dd>{h.floors}</dd></div>
                    <div><dt>Grade</dt><dd>{h.grade} · {GRADES[h.grade] ?? ''}</dd></div>
                    <div><dt>Condition</dt><dd>{h.condition} · {CONDITIONS[h.condition] ?? ''}</dd></div>
                    <div><dt>Year built</dt><dd>{h.yr_built}{h.yr_renovated ? ` (renovated ${h.yr_renovated})` : ''}</dd></div>
                    <div><dt>Waterfront</dt><dd>{h.waterfront ? 'Yes' : 'No'}</dd></div>
                  </dl>
                </div>
                <div className="card">
                  <div className="card-head"><h2>Key price drivers</h2><p className="muted small">Largest SHAP effects for this house.</p></div>
                  <div className="drivers">
                    {ups.map((e) => (
                      <div key={e.feature} className="driver up"><Icon name="arrow" className="icon-svg rot-up" /><span>{e.feature}</span><b className="tabular">{signedPct(e.effect_pct)}</b></div>
                    ))}
                    {downs.map((e) => (
                      <div key={e.feature} className="driver down"><Icon name="arrow" className="icon-svg rot-down" /><span>{e.feature}</span><b className="tabular">{signedPct(e.effect_pct)}</b></div>
                    ))}
                    {!ups.length && !downs.length && <p className="muted small">No strong drivers for this house.</p>}
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <h2>Why this price?</h2>
                  <p className="muted small">SHAP contributions: starting from the average house ({moneyShort(result.explanation.baseline_price)}), each feature moves the estimate up or down.</p>
                </div>
                <ShapChart effects={result.explanation.effects} baseline={result.explanation.baseline_price}
                  predicted={result.explanation.predicted_price} />
              </div>

              <div className="grid-2b">
                <div className="card">
                  <div className="card-head">
                    <h2>Is the asking price fair?</h2>
                    <p className="muted small">Compares a listing price with the estimate and its 90% range.</p>
                  </div>
                  <form className="btn-row" onSubmit={checkAsking}>
                    <input type="number" min={10001} step="any" placeholder="Asking price, e.g. 650000" required
                      value={asking} onChange={(e) => setAsking(e.target.value)} style={{ flex: 1, minWidth: 160 }} aria-label="Asking price" />
                    <button className="btn secondary" type="submit">Check</button>
                  </form>
                  {assessment && (
                    <div style={{ display: 'grid', gap: 8 }}>
                      <div className="btn-row">
                        <AssessBadge verdict={assessment.verdict} label={assessment.label} />
                        <span className="muted tabular">{signedPct(assessment.difference_pct)} vs estimate</span>
                      </div>
                      <p className="small">{assessment.message}</p>
                    </div>
                  )}
                </div>
                <div className="card">
                  <div className="card-head">
                    <h2>Compare it</h2>
                    <p className="muted small">Save this house to compare up to five side by side.</p>
                  </div>
                  <form className="btn-row" onSubmit={(e) => { e.preventDefault(); onAddToCompare(label.trim() || `${h.sqft_living} sq ft in ${h.zipcode}`, h); setLabel('') }}>
                    <input placeholder="Name, e.g. Redmond 3-bed" maxLength={60} value={label}
                      onChange={(e) => setLabel(e.target.value)} style={{ flex: 1, minWidth: 160 }} aria-label="Comparison label" />
                    <button className="btn secondary" type="submit">Add to comparison</button>
                  </form>
                </div>
              </div>
              <p className="note">{p.note}</p>
            </>
          )}
        </div>
      </div>
    </>
  )
}
