import { useEffect, useMemo, useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api.js'
import { money, moneyShort, num, pct, signedPct } from '../format.js'
import ChartTooltip from '../components/ChartTooltip.jsx'
import Icon from '../components/Icons.jsx'

const axis = { tick: { fill: 'var(--text-2)', fontSize: 12 }, stroke: 'var(--axis)' }
const LOG_TICKS = [100000, 250000, 500000, 1000000, 2500000, 5000000]
const LOG_DOMAIN = [70000, 8000000]

// Value written inside the end of each coverage bar: dark ink on the light bar, white on the accent bar
function CoverageLabel({ x, y, width, height, value, index }) {
  return (
    <text x={x + width - 8} y={y + height / 2} dy={4} textAnchor="end" fontSize={12} fontWeight={600}
      fill={index === 1 ? '#ffffff' : '#0b0b0b'}>{pct(value)}</text>
  )
}

function Kpi({ icon, label, value, sub, tone = '' }) {
  return (
    <div className="kpi-tile">
      <div className={`stat-icon ${tone}`}><Icon name={icon} /></div>
      <div className="kpi-body">
        <span className="label">{label}</span>
        <span className="value tabular">{value}</span>
        <span className="small muted">{sub}</span>
      </div>
    </div>
  )
}

// Residual histogram bars: label like "−10 to −5%" or "$−50K to −25K"
export function binLabel(b, unit) {
  const f = unit === 'pct' ? (v) => `${v > 0 ? '+' : ''}${v}%` : (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${moneyShort(Math.abs(v))}`
  if (b.open_low) return `≤ ${f(b.to)}`
  if (b.open_high) return `≥ ${f(b.from)}`
  return `${f(b.from)} to ${f(b.to)}`
}

export default function DashboardPage() {
  const [m, setM] = useState(null)
  const [ev, setEv] = useState(null)
  const [error, setError] = useState(null)
  const [evError, setEvError] = useState(null)
  const [resUnit, setResUnit] = useState('pct')
  useEffect(() => {
    api.metrics().then(setM).catch((e) => setError(e.message))
    api.evaluation().then(setEv).catch((e) => setEvError(e.message))
  }, [])

  const hist = useMemo(() => {
    if (!ev) return []
    const src = resUnit === 'pct' ? ev.residual_hist_pct : ev.residual_hist_usd
    return src.map((b) => ({ ...b, mid: (b.from + b.to) / 2, name: binLabel(b, resUnit), share: (100 * b.count) / ev.n }))
  }, [ev, resUnit])

  if (error) return <div className="error" role="alert">{error}</div>
  if (!m) return <div className="empty">Loading model results…</div>

  const t = m.test_metrics
  const cv = m.cv_metrics
  const ranges = m.price_ranges
  const models = [...m.model_comparison_cv].sort((a, b) => b.MAPE - a.MAPE)
  const weights = Object.entries(m.stack_weights).map(([model, w]) => ({ model, weight: w * 100 }))
  const coverage = ranges && [
    { step: 'Quantile model only', coverage: ranges['test_coverage_raw_%'] },
    { step: 'After conformal calibration', coverage: ranges['test_coverage_calibrated_%'] },
  ]
  const bands = (ev?.by_price_band ?? []).map((b) => ({ ...b, name: `${moneyShort(b.low)}–${moneyShort(b.high)}` }))

  return (
    <>
      <div className="page-head dash-head">
        <div>
          <span className="kicker">ML analytics</span>
          <h1>Model performance</h1>
          <p className="muted">
            {m.model} trained on {num(m.train_rows)} sales and tested once on {num(m.test_rows)} sales it had never seen
            (King County, May 2014 – May 2015). Every number below is computed from those real predictions.
          </p>
        </div>
        <div className="meta-chips">
          <span className="chip"><Icon name="layers" />{m.model}</span>
          <span className="chip neutral">Trained {new Date(m.trained_at).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })}</span>
        </div>
      </div>

      <div className="kpi-grid">
        <Kpi icon="target" label="R² score (test)" value={t.R2.toFixed(3)} sub={`Explains ${(t.R2 * 100).toFixed(1)}% of price variation · CV ${cv.R2.toFixed(3)}`} />
        <Kpi icon="bolt" tone="teal" label="Mean absolute error (MAE)" value={money(t.MAE)} sub={`Median error ${money(t.MedAE)} · CV ${moneyShort(cv.MAE)}`} />
        <Kpi icon="chart" label="Root mean squared error (RMSE)" value={money(t.RMSE)} sub={`Penalises large misses · CV ${moneyShort(cv.RMSE)}`} />
        <Kpi icon="sparkle" tone="teal" label="Mean % error (MAPE)" value={pct(t.MAPE)} sub={`Average % off the real price · CV ${pct(cv.MAPE)}`} />
      </div>

      {ev && (
        <div className="strip">
          <div><b className="tabular">{pct(ev.metrics.within_10_pct)}</b><span>of test homes priced within ±10%</span></div>
          <div><b className="tabular">{pct(ev.metrics.within_20_pct)}</b><span>within ±20%</span></div>
          {ranges && <div><b className="tabular">{pct(ranges['test_coverage_calibrated_%'])}</b><span>real prices inside the 90% range</span></div>}
          <div><b className="tabular">{signedPct(ev.residual_median_pct, 2)}</b><span>median error (≈ no systematic bias)</span></div>
        </div>
      )}
      {evError && !ev && <div className="error" role="alert">Could not load the test-set charts: {evError}</div>}

      {ev && (
        <div className="grid-2b">
          <div className="card">
            <div className="card-head">
              <h2>Actual vs predicted price</h2>
              <p className="muted small">{num(ev.scatter_n)} of the {num(ev.n)} test homes (a fixed random sample), log scale. Points on the line are perfect predictions; dashed lines mark ±20%.</p>
            </div>
            <ResponsiveContainer width="100%" height={360}>
              <ScatterChart margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                <CartesianGrid stroke="var(--grid)" />
                <XAxis type="number" dataKey="actual" name="Actual" scale="log" domain={LOG_DOMAIN} ticks={LOG_TICKS} allowDataOverflow
                  tickFormatter={moneyShort} {...axis} label={{ value: 'Actual sale price', position: 'insideBottom', offset: -14, fill: 'var(--text-2)', fontSize: 12 }} />
                <YAxis type="number" dataKey="predicted" name="Predicted" scale="log" domain={LOG_DOMAIN} ticks={LOG_TICKS} allowDataOverflow
                  tickFormatter={moneyShort} {...axis} width={64} label={{ value: 'Predicted', angle: -90, position: 'insideLeft', fill: 'var(--text-2)', fontSize: 12 }} />
                <ReferenceLine segment={[{ x: LOG_DOMAIN[0], y: LOG_DOMAIN[0] * 1.2 }, { x: LOG_DOMAIN[1] / 1.2, y: LOG_DOMAIN[1] }]} stroke="var(--text-2)" strokeDasharray="4 4" ifOverflow="hidden" />
                <ReferenceLine segment={[{ x: LOG_DOMAIN[0], y: LOG_DOMAIN[0] * 0.8 }, { x: LOG_DOMAIN[1], y: LOG_DOMAIN[1] * 0.8 }]} stroke="var(--text-2)" strokeDasharray="4 4" ifOverflow="hidden" />
                <Scatter data={ev.scatter} fill="#3478d4" fillOpacity={0.35} isAnimationActive={false} shape={(p) => <circle cx={p.cx} cy={p.cy} r={3} fill="#3478d4" fillOpacity={0.35} />} />
                <ReferenceLine segment={[{ x: LOG_DOMAIN[0], y: LOG_DOMAIN[0] }, { x: LOG_DOMAIN[1], y: LOG_DOMAIN[1] }]} stroke="var(--navy)" strokeWidth={2} ifOverflow="hidden" />
                <Tooltip cursor={{ strokeDasharray: '3 3' }}
                  content={<ChartTooltip title={() => 'Test home'}
                    rows={(d) => [['Actual', money(d.actual)], ['Predicted', money(d.predicted)], ['Error', signedPct(d.error_pct)]]} />} />
              </ScatterChart>
            </ResponsiveContainer>
            <div className="legend">
              <span><i className="swatch" style={{ background: '#3478d4', opacity: 0.6, borderRadius: '50%' }} />Test home</span>
              <span><i className="swatch" style={{ height: 2, background: 'var(--navy)', borderRadius: 0 }} />Perfect prediction</span>
              <span><i className="swatch" style={{ height: 0, borderTop: '2px dashed var(--text-2)', borderRadius: 0 }} />±20%</span>
            </div>
          </div>

          <div className="card">
            <div className="card-head-row">
              <div className="card-head">
                <h2>Residual distribution</h2>
                <p className="muted small">Prediction minus actual price, all {num(ev.n)} test homes. Centred on zero = no systematic over- or under-pricing.</p>
              </div>
              <div className="segmented" role="tablist" aria-label="Residual unit">
                <button role="tab" aria-selected={resUnit === 'pct'} className={resUnit === 'pct' ? 'on' : ''} onClick={() => setResUnit('pct')}>% of price</button>
                <button role="tab" aria-selected={resUnit === 'usd'} className={resUnit === 'usd' ? 'on' : ''} onClick={() => setResUnit('usd')}>Dollars</button>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={330}>
              <BarChart data={hist} margin={{ top: 8, right: 16, bottom: 24, left: 0 }} barCategoryGap={1}>
                <CartesianGrid vertical={false} stroke="var(--grid)" />
                <XAxis dataKey="mid" type="number" {...axis}
                  domain={resUnit === 'pct' ? [-50, 50] : [-250000, 250000]}
                  ticks={resUnit === 'pct' ? [-50, -25, 0, 25, 50] : [-250000, -125000, 0, 125000, 250000]}
                  tickFormatter={(v) => (resUnit === 'pct' ? `${v > 0 ? '+' : ''}${v}%` : `${v > 0 ? '+' : v < 0 ? '−' : ''}${moneyShort(Math.abs(v))}`)}
                  label={{ value: resUnit === 'pct' ? 'Error (% of real price)' : 'Error ($)', position: 'insideBottom', offset: -14, fill: 'var(--text-2)', fontSize: 12 }} />
                <ReferenceLine x={0} stroke="var(--navy)" strokeDasharray="4 3" />
                <YAxis {...axis} width={48} />
                <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                  content={<ChartTooltip title={(d) => d.name} rows={(d) => [['Homes', num(d.count)], ['Share', pct(d.share)]]} />} />
                <Bar dataKey="count" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {hist.map((b) => <Cell key={b.name} fill={Math.abs(b.mid) <= (resUnit === 'pct' ? 10 : 50000) ? '#3478d4' : '#a9caf2'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="note">
              Darker bars: within ±{resUnit === 'pct' ? '10%' : '$50K'}. The end bars also hold the larger misses
              {resUnit === 'usd' && ` (${ev.residual_tails_usd.below} below −$250K, ${ev.residual_tails_usd.above} above +$250K)`}.
              Mean residual{'\u00a0'}{ev.residual_mean < 0 ? '−' : '+'}{money(Math.abs(ev.residual_mean))}.
            </p>
          </div>
        </div>
      )}

      <div className="grid-2b">
        {ev && (
          <div className="card">
            <div className="card-head">
              <h2>Accuracy by price band</h2>
              <p className="muted small">Test homes split into five equal groups by real price. Bar = average % error (MAPE).</p>
            </div>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={bands} margin={{ top: 20, right: 8, bottom: 4, left: 0 }} barCategoryGap="25%">
                <CartesianGrid vertical={false} stroke="var(--grid)" />
                <XAxis dataKey="name" {...axis} tick={{ fill: 'var(--text)', fontSize: 11 }} interval={0} tickLine={false} />
                <YAxis {...axis} width={44} tickFormatter={(v) => `${v}%`} />
                <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                  content={<ChartTooltip title={(d) => `${money(d.low)} – ${money(d.high)}`}
                    rows={(d) => [['Homes', num(d.houses)], ['MAPE', pct(d.MAPE, 2)], ['MAE', money(d.MAE)], ['Average bias', signedPct(d.bias_pct)]]} />} />
                <Bar dataKey="MAPE" fill="#3478d4" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <LabelList dataKey="MAPE" position="top" formatter={(v) => pct(v)} style={{ fill: 'var(--text)', fontSize: 12, fontWeight: 600 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="note">The cheapest homes are hardest in % terms (small prices make small misses look big); the most expensive have the largest dollar errors.</p>
          </div>
        )}

        <div className="card">
          <div className="card-head">
            <h2>Model comparison (5-fold cross-validation)</h2>
            <p className="muted small">Lower MAPE is better. The highlighted model is the one in use.</p>
          </div>
          <ResponsiveContainer width="100%" height={40 * models.length + 40}>
            <BarChart data={models} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }} barCategoryGap={8}>
              <CartesianGrid horizontal={false} stroke="var(--grid)" />
              <XAxis type="number" domain={[0, 'auto']} tickFormatter={(v) => `${v}%`} {...axis} />
              <YAxis type="category" dataKey="model" width={140} tick={{ fill: 'var(--text)', fontSize: 12 }} stroke="var(--axis)" tickLine={false} />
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
      </div>

      <div className="grid-2b">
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
            <p className="note">Conformal calibration widened the ranges by {pct(ranges.conformal_adjustment_pct)} so they keep their promise. Typical range width: {pct(ranges['test_median_width_%_of_price'], 0)} of the price.</p>
          </div>
        )}
        {weights.length > 0 && (
          <div className="card">
            <div className="card-head">
              <h2>What the ensemble listens to</h2>
              <p className="muted small">Weight of each model in the final stacking ensemble (learned on cross-validated predictions).</p>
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

      <div className="card">
        <div className="card-head"><h2>All numbers</h2><p className="muted small">Cross-validation on the training set for every candidate, then one final check on the held-out test set.</p></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th className="num">MAPE</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">R²</th></tr></thead>
            <tbody>
              {[...models].reverse().map((d) => (
                <tr key={d.model} className={d.model === m.model ? 'highlight' : ''}>
                  <td>{d.model} <span className="muted small">(CV)</span></td><td className="num">{pct(d.MAPE, 2)}</td><td className="num">{money(d.MAE)}</td>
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
      </div>
    </>
  )
}
