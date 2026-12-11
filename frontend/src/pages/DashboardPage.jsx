import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { money, pct } from '../format.js'
import ChartTooltip from '../components/ChartTooltip.jsx'

// Value written inside the end of each coverage bar: dark ink on the light bar, white on the accent bar
function CoverageLabel({ x, y, width, height, value, index }) {
  return (
    <text x={x + width - 8} y={y + height / 2} dy={4} textAnchor="end" fontSize={12} fontWeight={600}
      fill={index === 1 ? '#ffffff' : '#0b0b0b'}>{pct(value)}</text>
  )
}

const axis = { tick: { fill: 'var(--text-2)', fontSize: 12 }, stroke: 'var(--axis)' }

export default function DashboardPage() {
  const [m, setM] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { api.metrics().then(setM).catch((e) => setError(e.message)) }, [])

  if (error) return <div className="error" role="alert">{error}</div>
  if (!m) return <div className="empty">Loading model results…</div>

  const t = m.test_metrics
  const ranges = m.price_ranges
  const models = [...m.model_comparison_cv].sort((a, b) => b.MAPE - a.MAPE)
  const weights = Object.entries(m.stack_weights).map(([model, w]) => ({ model, weight: w * 100 }))
  const coverage = ranges && [
    { step: 'Quantile model only', coverage: ranges['test_coverage_raw_%'] },
    { step: 'After conformal calibration', coverage: ranges['test_coverage_calibrated_%'] },
  ]

  return (
    <>
      <div className="page-head">
        <h1>How good is the model?</h1>
        <p className="muted">
          {m.model} trained on {m.train_rows.toLocaleString()} sales and tested once on {m.test_rows.toLocaleString()} sales
          it had never seen (King County, May 2014 – May 2015).
        </p>
      </div>

      <div className="kpis">
        <div className="kpi"><span className="label">Typical error (MAPE, test)</span><span className="value tabular">{pct(t.MAPE)}</span>
          <span className="small muted">average % off the real sale price</span></div>
        <div className="kpi"><span className="label">Mean absolute error (test)</span><span className="value tabular">{money(t.MAE)}</span>
          <span className="small muted">median error {money(t.MedAE)}</span></div>
        <div className="kpi"><span className="label">R² (test)</span><span className="value tabular">{t.R2.toFixed(3)}</span>
          <span className="small muted">share of price differences explained</span></div>
        {ranges && <div className="kpi"><span className="label">90% range coverage (test)</span>
          <span className="value tabular">{pct(ranges['test_coverage_calibrated_%'])}</span>
          <span className="small muted">of real prices fell inside the range</span></div>}
      </div>

      <div className="grid-2" style={{ gridTemplateColumns: '1.3fr 1fr' }}>
        <div className="card">
          <div className="card-head">
            <h2>Model comparison (5-fold cross-validation)</h2>
            <p className="muted small">Lower MAPE is better. The highlighted model is the one in use.</p>
          </div>
          <ResponsiveContainer width="100%" height={40 * models.length + 40}>
            <BarChart data={models} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }} barCategoryGap={8}>
              <CartesianGrid horizontal={false} stroke="var(--grid)" />
              <XAxis type="number" domain={[0, 14]} ticks={[0, 2, 4, 6, 8, 10, 12, 14]} tickFormatter={(v) => `${v}%`} {...axis} />
              <YAxis type="category" dataKey="model" width={150} tick={{ fill: 'var(--text)', fontSize: 13 }} stroke="var(--axis)" tickLine={false} />
              <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                content={<ChartTooltip title={(d) => d.model}
                  rows={(d) => [['MAPE', pct(d.MAPE, 2)], ['MAE', money(d.MAE)], ['RMSE', money(d.RMSE)], ['R²', d.R2.toFixed(3)]]} />} />
              <Bar dataKey="MAPE" radius={4} isAnimationActive={false}>
                {models.map((d) => <Cell key={d.model} fill={d.model === m.model ? 'var(--accent)' : 'var(--seq-2)'} />)}
                <LabelList dataKey="MAPE" position="right" formatter={(v) => pct(v, 2)} style={{ fill: 'var(--text)', fontSize: 12 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="stack">
          {coverage && (
            <div className="card">
              <div className="card-head">
                <h2>Do the price ranges hold?</h2>
                <p className="muted small">Share of test houses whose real price fell inside the 90% range. Target: 90%.</p>
              </div>
              <ResponsiveContainer width="100%" height={150}>
                <BarChart data={coverage} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }} barCategoryGap={10}>
                  <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v}%`} {...axis} />
                  <YAxis type="category" dataKey="step" width={130} tick={{ fill: 'var(--text)', fontSize: 12 }} stroke="var(--axis)" tickLine={false} />
                  <ReferenceLine x={90} stroke="var(--text)" strokeDasharray="4 3" />
                  <Bar dataKey="coverage" radius={4} isAnimationActive={false}>
                    {coverage.map((d, i) => <Cell key={d.step} fill={i === 1 ? 'var(--accent)' : 'var(--seq-2)'} />)}
                    <LabelList dataKey="coverage" content={CoverageLabel} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <div className="legend"><span><i className="swatch" style={{ width: 0, borderLeft: '2px dashed var(--text)', borderRadius: 0 }} />90% target</span></div>
              <p className="note">Conformal calibration widened the ranges by {pct(ranges.conformal_adjustment_pct)} so they keep their promise. Typical range width: {pct(ranges['test_median_width_%_of_price'], 0)} of the price.</p>
            </div>
          )}
          {weights.length > 0 && (
            <div className="card">
              <div className="card-head">
                <h2>What the ensemble listens to</h2>
                <p className="muted small">Weight of each model in the final stacking ensemble.</p>
              </div>
              <ResponsiveContainer width="100%" height={40 * weights.length + 30}>
                <BarChart data={weights} layout="vertical" margin={{ top: 4, right: 48, bottom: 4, left: 8 }} barCategoryGap={8}>
                  <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v}%`} {...axis} />
                  <YAxis type="category" dataKey="model" width={130} tick={{ fill: 'var(--text)', fontSize: 12 }} stroke="var(--axis)" tickLine={false} />
                  <Bar dataKey="weight" fill="var(--accent)" radius={4} isAnimationActive={false}>
                    <LabelList dataKey="weight" position="right" formatter={(v) => pct(v, 0)} style={{ fill: 'var(--text)', fontSize: 12 }} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h2>All numbers</h2>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model (cross-validation)</th><th className="num">MAPE</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">R²</th></tr></thead>
            <tbody>
              {[...models].reverse().map((d) => (
                <tr key={d.model} className={d.model === m.model ? 'highlight' : ''}>
                  <td>{d.model}</td><td className="num">{pct(d.MAPE, 2)}</td><td className="num">{money(d.MAE)}</td>
                  <td className="num">{money(d.RMSE)}</td><td className="num">{d.R2.toFixed(3)}</td>
                </tr>
              ))}
              <tr>
                <td><b>{m.model}, held-out test set</b></td><td className="num"><b>{pct(t.MAPE, 2)}</b></td><td className="num"><b>{money(t.MAE)}</b></td>
                <td className="num"><b>{money(t.RMSE)}</b></td><td className="num"><b>{t.R2.toFixed(3)}</b></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="note">Models trained {new Date(m.trained_at).toLocaleString()}.</p>
      </div>
    </>
  )
}
