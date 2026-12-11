import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ErrorBar, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { money, moneyShort, signedPct } from '../format.js'
import ChartTooltip from '../components/ChartTooltip.jsx'

export const MAX_COMPARE = 5

export default function ComparePage({ items, onRemove, onClear, goToEstimate }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  // Re-run the comparison whenever the list changes
  useEffect(() => {
    if (items.length < 2) { setData(null); return }
    let cancelled = false
    setBusy(true); setError(null)
    api.compare(items)
      .then((d) => { if (!cancelled) setData(d) })
      .catch((e) => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setBusy(false) })
    return () => { cancelled = true }
  }, [items])

  const rows = (data?.results ?? []).map((r) => ({
    ...r,
    low: r.price_range_90[0],
    high: r.price_range_90[1],
    // ErrorBar wants the distance below/above the bar's value
    rangeErr: [r.predicted_price - r.price_range_90[0], r.price_range_90[1] - r.predicted_price],
  }))

  return (
    <>
      <div className="page-head">
        <h1>Compare houses</h1>
        <p className="muted">
          Add up to {MAX_COMPARE} houses from the <button className="btn ghost" style={{ padding: 0, color: 'var(--accent)' }} onClick={goToEstimate}>Estimate</button> page.
          Tip: estimate the same house with a different zip code or grade to see what location or quality is worth.
        </p>
      </div>

      {items.length < 2 && (
        <div className="empty">
          {items.length === 0 ? 'No houses added yet.' : 'One house added. Add at least one more to compare.'}
          {' '}On the Estimate page, press <b>Add to comparison</b> under a result.
        </div>
      )}
      {error && <div className="error" role="alert">{error}</div>}

      {items.length > 0 && (
        <div className="card">
          <div className="btn-row" style={{ justifyContent: 'space-between' }}>
            <h2>Your list ({items.length}/{MAX_COMPARE})</h2>
            <button className="btn ghost" onClick={onClear}>Clear all</button>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>House</th><th>Details</th><th className="num">Estimate</th><th className="num">90% range</th>
                  <th className="num">$/sq ft</th><th>Segment</th><th>Biggest price drivers</th><th /></tr>
              </thead>
              <tbody>
                {items.map((it, i) => {
                  const r = data?.results?.[i]
                  const h = it.house
                  return (
                    <tr key={i} className={r && data.most_expensive === r.label ? '' : ''}>
                      <td><b>{it.label}</b>
                        {r && data.cheapest === r.label && <div><span className="chip">Cheapest</span></div>}
                        {r && data.most_expensive === r.label && <div><span className="chip">Most expensive</span></div>}
                      </td>
                      <td className="small muted">zip {h.zipcode} · {h.bedrooms} bd · {h.bathrooms} ba · {h.sqft_living.toLocaleString()} sq ft · grade {h.grade} · built {h.yr_built}</td>
                      <td className="num"><b>{r ? money(r.predicted_price) : busy ? '…' : '–'}</b></td>
                      <td className="num">{r ? `${moneyShort(r.price_range_90[0])} – ${moneyShort(r.price_range_90[1])}` : ''}</td>
                      <td className="num">{r ? `$${r.price_per_sqft.toFixed(0)}` : ''}</td>
                      <td>{r?.segment}</td>
                      <td className="small">{r?.top_effects.map((e) => `${e.feature} ${signedPct(e.effect_pct)}`).join(', ')}</td>
                      <td><button className="btn ghost" onClick={() => onRemove(i)} aria-label={`Remove ${it.label}`}>Remove</button></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {rows.length >= 2 && (
        <div className="card">
          <div className="card-head">
            <h2>Estimated price with 90% range</h2>
            <p className="muted small">Bars are the estimates; the whiskers show each house's 90% price range.</p>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={rows} margin={{ top: 10, right: 16, bottom: 4, left: 8 }} barCategoryGap="30%">
              <CartesianGrid vertical={false} stroke="var(--grid)" />
              <XAxis dataKey="label" tick={{ fill: 'var(--text)', fontSize: 13 }} stroke="var(--axis)" tickLine={false} />
              <YAxis tickFormatter={moneyShort} tick={{ fill: 'var(--text-2)', fontSize: 12 }} stroke="var(--axis)" width={64} />
              <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                content={<ChartTooltip title={(d) => d.label}
                  rows={(d) => [['Estimate', money(d.predicted_price)], ['90% range', `${moneyShort(d.low)} – ${moneyShort(d.high)}`], ['Segment', d.segment]]} />} />
              <Bar dataKey="predicted_price" fill="var(--accent)" radius={[4, 4, 0, 0]} maxBarSize={80} isAnimationActive={false}>
                <ErrorBar dataKey="rangeErr" width={14} strokeWidth={2} stroke="var(--text-2)" direction="y" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </>
  )
}
