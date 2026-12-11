import { Fragment, useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { money, moneyShort, num, signedPct } from '../format.js'
import { CONDITIONS, EXAMPLE_HOUSE, GRADES, VIEWS } from '../houseOptions.js'
import ChartTooltip from '../components/ChartTooltip.jsx'
import Icon from '../components/Icons.jsx'

export const MAX_COMPARE = 5

// One fixed colour per slot (checked for colour-blind separation). A property keeps its colour everywhere.
export const SERIES = ['#3478d4', '#f47230', '#19a99a', '#f2a600', '#ee7fac']

// Ready-made set for a first look: the example house in three different places, and a bigger version.
export const EXAMPLE_SET = [
  { label: 'Redmond (example)', house: EXAMPLE_HOUSE },
  { label: 'Same house in Kent', house: { ...EXAMPLE_HOUSE, zipcode: '98042' } },
  { label: 'Same house in Seattle', house: { ...EXAMPLE_HOUSE, zipcode: '98103' } },
  { label: 'Bigger, better build', house: { ...EXAMPLE_HOUSE, sqft_living: 3200, grade: 10, bathrooms: 3 } },
]

// Rows of the side-by-side table. better: which direction is "better" for the buyer/owner (for highlighting).
const ROWS = [
  { key: 'estimate', label: 'Estimated price', get: (h, r) => r?.predicted_price, fmt: money, group: 'Valuation' },
  { key: 'range', label: '90% price range', get: (h, r) => r && r.price_range_90[1] - r.price_range_90[0],
    show: (h, r) => r ? `${moneyShort(r.price_range_90[0])} – ${moneyShort(r.price_range_90[1])}` : '–', group: 'Valuation' },
  { key: 'ppsf', label: 'Price per sq ft', get: (h, r) => r?.price_per_sqft, fmt: (v) => `$${v.toFixed(0)}`, better: 'low', group: 'Valuation' },
  { key: 'segment', label: 'Market segment', get: (h, r) => r?.segment, group: 'Valuation' },
  { key: 'zipcode', label: 'Zip code', get: (h) => h.zipcode, group: 'Location' },
  { key: 'sqft_living', label: 'Living area', get: (h) => h.sqft_living, fmt: (v) => `${num(v)} sq ft`, better: 'high', group: 'Size' },
  { key: 'sqft_lot', label: 'Lot size', get: (h) => h.sqft_lot, fmt: (v) => `${num(v)} sq ft`, better: 'high', group: 'Size' },
  { key: 'bedrooms', label: 'Bedrooms', get: (h) => h.bedrooms, fmt: String, better: 'high', group: 'Size' },
  { key: 'bathrooms', label: 'Bathrooms', get: (h) => Math.round(h.bathrooms), fmt: String, better: 'high', group: 'Size' },
  { key: 'floors', label: 'Floors', get: (h) => h.floors, fmt: String, group: 'Size' },
  { key: 'grade', label: 'Build grade', get: (h) => h.grade, fmt: (v) => `${v} · ${GRADES[v] ?? ''}`, better: 'high', group: 'Quality' },
  { key: 'condition', label: 'Condition', get: (h) => h.condition, fmt: (v) => `${v} · ${CONDITIONS[v] ?? ''}`, better: 'high', group: 'Quality' },
  { key: 'view', label: 'View', get: (h) => h.view ?? 0, fmt: (v) => VIEWS[v] ?? v, better: 'high', group: 'Quality' },
  { key: 'waterfront', label: 'Waterfront', get: (h) => (h.waterfront ? 'Yes' : 'No'), group: 'Quality' },
  { key: 'yr_built', label: 'Year built', get: (h) => h.yr_built, fmt: String, better: 'high', group: 'Age' },
  { key: 'yr_renovated', label: 'Renovated', get: (h) => h.yr_renovated || 0, fmt: (v) => (v ? String(v) : 'Never'), group: 'Age' },
]

// For one table row: does it differ between properties, and which cells are the best / worst?
export function rowStats(values, better) {
  const present = values.filter((v) => v != null)
  const differs = new Set(present.map(String)).size > 1
  if (!differs || !better || present.some((v) => typeof v !== 'number')) return { differs, best: null, worst: null }
  const max = Math.max(...present), min = Math.min(...present)
  // Only highlight a value that stands out: one property holds it (ties are not highlighted)
  const unique = (v) => (present.filter((x) => x === v).length === 1 ? v : null)
  return { differs, best: unique(better === 'high' ? max : min), worst: unique(better === 'high' ? min : max) }
}

const METRICS = [
  { id: 'price', name: 'Estimated price', get: (r) => r.predicted_price, fmt: moneyShort, withRange: true },
  { id: 'ppsf', name: 'Price per sq ft', get: (r) => r.price_per_sqft, fmt: (v) => `$${Math.round(v)}` },
  { id: 'size', name: 'Living area', get: (r, h) => h.sqft_living, fmt: (v) => `${num(v)} sq ft` },
]

export default function ComparePage({ items, onRemove, onClear, onLoadExample, goToEstimate }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const [onlyDiff, setOnlyDiff] = useState(false)
  const [metric, setMetric] = useState('price')
  const [baseline, setBaseline] = useState(0)

  // Re-run the comparison whenever the list changes
  useEffect(() => {
    if (baseline >= items.length) setBaseline(0)
    if (items.length < 2) { setData(null); return }
    let cancelled = false
    setBusy(true); setError(null)
    api.compare(items)
      .then((d) => { if (!cancelled) setData(d) })
      .catch((e) => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setBusy(false) })
    return () => { cancelled = true }
  }, [items])

  const results = data?.results?.length === items.length ? data.results : null
  const m = METRICS.find((x) => x.id === metric)

  const chartRows = useMemo(() => (results ?? []).map((r, i) => ({
    ...r, color: SERIES[i], value: m.get(r, items[i].house),
    rangeErr: m.withRange ? [r.predicted_price - r.price_range_90[0], r.price_range_90[1] - r.predicted_price] : [0, 0],
  })), [results, metric, items])

  const insights = useMemo(() => {
    if (!results) return null
    const prices = results.map((r) => r.predicted_price)
    const hi = Math.max(...prices), lo = Math.min(...prices)
    const ppsf = results.map((r) => r.price_per_sqft)
    const bestValue = ppsf.indexOf(Math.min(...ppsf))
    // Overlapping 90% ranges: the difference between those two may not be meaningful
    const top = prices.indexOf(hi), bottom = prices.indexOf(lo)
    const overlap = results[bottom].price_range_90[1] >= results[top].price_range_90[0]
    return { gap: hi - lo, gapPct: (100 * (hi - lo)) / lo, top, bottom, bestValue, overlap }
  }, [results])

  const tableRows = ROWS.map((row) => {
    const values = items.map((it, i) => row.get(it.house, results?.[i]))
    return { ...row, values, ...rowStats(values, row.better) }
  })
  const shown = onlyDiff ? tableRows.filter((r) => r.differs) : tableRows
  const nDiff = tableRows.filter((r) => r.differs).length

  return (
    <>
      <div className="page-head">
        <span className="kicker">Side-by-side analysis</span>
        <h1>Compare properties</h1>
        <p className="muted">Value up to {MAX_COMPARE} homes with the same model and see exactly where they differ.</p>
      </div>

      {items.length < 2 && (
        <div className="empty-state">
          <div className="stat-icon"><Icon name="compare" /></div>
          <h2>{items.length === 0 ? 'No properties to compare yet' : 'Add one more property to compare'}</h2>
          <p className="muted">On the Estimate page, value a house and press <b>Add to comparison</b>. Or load a ready-made set to see how location and build quality change the price.</p>
          <div className="btn-row" style={{ justifyContent: 'center' }}>
            <button className="btn" onClick={goToEstimate}>Go to Estimate <Icon name="arrow" /></button>
            <button className="btn secondary" onClick={onLoadExample}>Load example comparison</button>
          </div>
          {items.length === 1 && <p className="small muted">In your list: <b>{items[0].label}</b></p>}
        </div>
      )}
      {error && <div className="error" role="alert">{error}</div>}

      {items.length >= 2 && (
        <>
          <div className="toolbar">
            <span className="muted small">{items.length} of {MAX_COMPARE} properties{busy ? ' · updating…' : ''}</span>
            <div className="btn-row">
              {items.length < MAX_COMPARE && <button className="btn secondary" onClick={goToEstimate}><Icon name="plus" />Add property</button>}
              <button className="btn ghost" onClick={onClear}>Clear all</button>
            </div>
          </div>

          <div className="cmp-cards" style={{ '--n': items.length }}>
            {items.map((it, i) => {
              const r = results?.[i]
              const tags = []
              if (insights && i === insights.top) tags.push(['Highest price', ''])
              if (insights && i === insights.bottom) tags.push(['Lowest price', ''])
              if (insights && i === insights.bestValue) tags.push(['Best $/sq ft', 'teal'])
              const base = results?.[baseline]
              const delta = r && base && i !== baseline ? (100 * (r.predicted_price - base.predicted_price)) / base.predicted_price : null
              return (
                <article key={i} className={`cmp-card ${i === baseline ? 'is-base' : ''}`} style={{ '--c': SERIES[i] }}>
                  <div className="cmp-card-top">
                    <span className="cmp-dot" aria-hidden="true" />
                    <h3 title={it.label}>{it.label}</h3>
                    <button className="icon-btn" onClick={() => onRemove(i)} aria-label={`Remove ${it.label}`}><Icon name="close" /></button>
                  </div>
                  <div className="cmp-price tabular">{r ? money(r.predicted_price) : <span className="skeleton" />}</div>
                  <div className="small muted tabular">{r ? `90%: ${moneyShort(r.price_range_90[0])} – ${moneyShort(r.price_range_90[1])}` : ' '}</div>
                  <div className="small muted">zip {it.house.zipcode} · {it.house.bedrooms} bd · {Math.round(it.house.bathrooms)} ba · {num(it.house.sqft_living)} sq ft</div>
                  <div className="cmp-tags">
                    {tags.map(([t, tone]) => <span key={t} className={`chip ${tone}`}>{t}</span>)}
                  </div>
                  <div className="cmp-foot">
                    {i === baseline
                      ? <span className="chip neutral">Baseline</span>
                      : <>
                          <span className={`delta tabular ${delta > 0 ? 'up' : delta < 0 ? 'down' : ''}`}>{delta == null ? '' : `${signedPct(delta)} vs baseline`}</span>
                          <button className="link-btn" onClick={() => setBaseline(i)}>Set as baseline</button>
                        </>}
                  </div>
                </article>
              )
            })}
          </div>

          {insights && (
            <div className="insight-row">
              <div className="mini"><span className="label">Price gap</span>
                <span className="v tabular">{moneyShort(insights.gap)}</span>
                <span className="small muted">{items[insights.top].label} costs {insights.gapPct.toFixed(0)}% more than {items[insights.bottom].label}</span></div>
              <div className="mini"><span className="label">Best value per sq ft</span>
                <span className="v">{items[insights.bestValue].label}</span>
                <span className="small muted tabular">${results[insights.bestValue].price_per_sqft.toFixed(0)} per sq ft</span></div>
              <div className="mini"><span className="label">Is the gap certain?</span>
                <span className="v">{insights.overlap ? 'Ranges overlap' : 'Clear difference'}</span>
                <span className="small muted">{insights.overlap
                  ? 'The 90% ranges of the cheapest and dearest overlap, so the real gap could be smaller.'
                  : 'The 90% ranges of the cheapest and dearest do not overlap.'}</span></div>
            </div>
          )}

          <div className="card">
            <div className="card-head-row">
              <div className="card-head">
                <h2>Side-by-side details</h2>
                <p className="muted small"><span className="cell-best-key">Green</span> marks a property that stands out best in a row, <span className="cell-worst-key">red</span> one that stands out weakest. {nDiff} of {ROWS.length} attributes differ.</p>
              </div>
              <label className="switch">
                <input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} />
                <span className="switch-track" aria-hidden="true" />Show differences only
              </label>
            </div>
            <div className="table-wrap">
              <table className="cmp-table">
                <thead>
                  <tr><th>Attribute</th>
                    {items.map((it, i) => <th key={i}><span className="cmp-th"><i className="cmp-dot" style={{ '--c': SERIES[i] }} />{it.label}</span></th>)}
                  </tr>
                </thead>
                <tbody>
                  {shown.map((row, ri) => (
                    <Fragment key={row.key}>
                      {(ri === 0 || shown[ri - 1].group !== row.group) && (
                        <tr key={`g-${row.group}`} className="group-row"><td colSpan={items.length + 1}>{row.group}</td></tr>
                      )}
                      <tr className={row.differs ? 'differs' : ''}>
                        <th scope="row">{row.label}{row.differs && <span className="diff-flag" title="Differs between properties">≠</span>}</th>
                        {row.values.map((v, i) => {
                          const cls = row.best != null && v === row.best ? 'cell-best' : row.worst != null && v === row.worst ? 'cell-worst' : ''
                          const text = row.show ? row.show(items[i].house, results?.[i]) : v == null ? (busy ? '…' : '–') : row.fmt ? row.fmt(v) : v
                          return <td key={i} className={`tabular ${cls}`}>{text}</td>
                        })}
                      </tr>
                    </Fragment>
                  ))}
                  {!onlyDiff && results && (
                    <>
                      <tr className="group-row"><td colSpan={items.length + 1}>Biggest price drivers (SHAP)</td></tr>
                      <tr>
                        <th scope="row">Top 3 effects</th>
                        {results.map((r, i) => (
                          <td key={i}><ul className="effects">
                            {r.top_effects.map((e) => (
                              <li key={e.feature}><span>{e.feature}</span><b className={e.effect_pct >= 0 ? 'pos' : 'neg'}>{signedPct(e.effect_pct)}</b></li>
                            ))}
                          </ul></td>
                        ))}
                      </tr>
                    </>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {results && (
            <div className="card">
              <div className="card-head-row">
                <div className="card-head">
                  <h2>Comparison chart</h2>
                  <p className="muted small">{m.withRange ? 'Bars are the estimates; whiskers show each 90% price range.' : `${m.name} for each property.`}</p>
                </div>
                <div className="segmented" role="tablist" aria-label="Chart measure">
                  {METRICS.map((x) => (
                    <button key={x.id} role="tab" aria-selected={metric === x.id} className={metric === x.id ? 'on' : ''} onClick={() => setMetric(x.id)}>{x.name}</button>
                  ))}
                </div>
              </div>
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={chartRows} margin={{ top: 24, right: 16, bottom: 4, left: 8 }} barCategoryGap="28%">
                  <CartesianGrid vertical={false} stroke="var(--grid)" />
                  <XAxis dataKey="label" tick={{ fill: 'var(--text)', fontSize: 12 }} stroke="var(--axis)" tickLine={false} interval={0} />
                  <YAxis tickFormatter={m.fmt} tick={{ fill: 'var(--text-2)', fontSize: 12 }} stroke="var(--axis)" width={72} />
                  <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                    content={<ChartTooltip title={(d) => d.label}
                      rows={(d) => [[m.name, m.fmt(d.value)], ['90% range', `${moneyShort(d.price_range_90[0])} – ${moneyShort(d.price_range_90[1])}`], ['Segment', d.segment]]} />} />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={72} isAnimationActive={false}>
                    {chartRows.map((d) => <Cell key={d.label} fill={d.color} />)}
                    {m.withRange
                      ? <ErrorBar dataKey="rangeErr" width={14} strokeWidth={2} stroke="var(--navy)" direction="y" />
                      : <LabelList dataKey="value" position="top" formatter={m.fmt} style={{ fill: 'var(--text)', fontSize: 12, fontWeight: 600 }} />}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </>
      )}
    </>
  )
}
