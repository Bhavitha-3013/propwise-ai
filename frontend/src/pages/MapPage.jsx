import { useEffect, useMemo, useState } from 'react'
import { CircleMarker, MapContainer, Polygon, TileLayer, Tooltip as MapTooltip, useMap } from 'react-leaflet'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { money, moneyShort, num, pct, signedPct } from '../format.js'
import ChartTooltip from '../components/ChartTooltip.jsx'
import Icon from '../components/Icons.jsx'

// One blue hue, light -> dark = cheaper -> pricier (5 equal-count tiers)
export const STEPS = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']
const TIER_NAMES = ['Most affordable', 'Below average', 'Mid-market', 'Above average', 'Premium']

export function quantileBreaks(values, n = STEPS.length) {
  const s = [...values].sort((a, b) => a - b)
  return Array.from({ length: n - 1 }, (_, i) => s[Math.floor(((i + 1) * s.length) / n)])
}
export const binOf = (v, breaks) => breaks.filter((b) => v >= b).length

const MEASURES = {
  ppsf: { name: 'Price per sq ft', get: (z) => z.median_ppsf, fmt: (v) => `$${Math.round(v)}` },
  price: { name: 'Median price', get: (z) => z.median_price, fmt: moneyShort },
}

function tierLabel(i, breaks, fmt) {
  if (i === 0) return `under ${fmt(breaks[0])}`
  if (i === breaks.length) return `${fmt(breaks[i - 1])}+`
  return `${fmt(breaks[i - 1])} – ${fmt(breaks[i])}`
}

// Smoothly move the map to the selected zone
function FlyTo({ target }) {
  const map = useMap()
  useEffect(() => {
    if (!target) return
    if (target.length >= 3) map.flyToBounds(target, { padding: [60, 60], maxZoom: 12, duration: 0.6 })
    else map.flyTo(target, Math.max(map.getZoom(), 11), { duration: 0.6 })
  }, [target, map])
  return null
}

function ZoneDetails({ z, d, measure, onClose }) {
  const county = d.zone_details?.county_median_ppsf
  return (
    <div className="zone-panel">
      <div className="zone-panel-head">
        <div>
          <span className="kicker">Price zone {z.zone}</span>
          <h2>{z.top_zipcodes?.length ? `Around ${z.top_zipcodes.join(', ')}` : `Zone ${z.zone}`}</h2>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close zone details"><Icon name="close" /></button>
      </div>
      <div className="zone-badges">
        <span className="chip">#{z.value_rank} of {d.zones.length} by $/sq ft</span>
        {z.ppsf_vs_county_pct != null && <span className={`chip ${z.ppsf_vs_county_pct >= 0 ? '' : 'teal'}`}>{signedPct(z.ppsf_vs_county_pct, 0)} vs county</span>}
      </div>
      <div className="zone-stats">
        <div><span className="label">Median price</span><b className="tabular">{money(z.median_price)}</b></div>
        <div><span className="label">Median $/sq ft</span><b className="tabular">${z.median_ppsf.toFixed(0)}</b></div>
        <div><span className="label">Middle 50% of prices</span><b className="tabular">{moneyShort(z.price_p25)} – {moneyShort(z.price_p75)}</b></div>
        <div><span className="label">Sales in data</span><b className="tabular">{num(z.houses)}</b></div>
        <div><span className="label">Typical size</span><b className="tabular">{num(z.median_sqft)} sq ft</b></div>
        <div><span className="label">Typical grade</span><b className="tabular">{z.median_grade}</b></div>
        <div><span className="label">Typical year built</span><b className="tabular">{z.median_year_built}</b></div>
        <div><span className="label">Waterfront</span><b className="tabular">{pct(z.waterfront_pct)}</b></div>
      </div>
      <div className="zone-mix">
        <span className="label">Kinds of homes here</span>
        {(z.segment_mix ?? []).filter((s) => s.share_pct >= 1).map((s) => (
          <div key={s.segment} className="mix-row">
            <span>{s.segment}</span>
            <span className="mix-bar"><i style={{ width: `${s.share_pct}%` }} /></span>
            <b className="tabular">{pct(s.share_pct, 0)}</b>
          </div>
        ))}
      </div>
      <p className="note">{county != null && `County median: $${county.toFixed(0)} per sq ft. `} {measure === 'price' ? 'Colour shows median price.' : 'Colour shows median price per sq ft.'}</p>
    </div>
  )
}

export default function MapPage({ highlightZone, initialSegment = 'all' }) {
  const [d, setD] = useState(null)
  const [error, setError] = useState(null)
  const [measure, setMeasure] = useState('ppsf')
  const [tiers, setTiers] = useState(() => new Set(STEPS.map((_, i) => i)))
  const [segment, setSegment] = useState(initialSegment)
  const [selected, setSelected] = useState(null)
  const [flyTarget, setFlyTarget] = useState(null)
  useEffect(() => { api.mapData().then(setD).catch((e) => setError(e.message)) }, [])

  const zones = useMemo(() => {
    if (!d) return []
    const details = new Map((d.zone_details?.zones ?? []).map((z) => [z.zone, z]))
    return d.zones.map((z) => {
      const x = details.get(z.zone) ?? {}
      return { ...x, ...z, dominant: x.segment_mix?.[0]?.segment }
    })
  }, [d])

  if (error) return <div className="error" role="alert">{error}</div>
  if (!d) return <div className="empty">Loading map data…</div>

  const M = MEASURES[measure]
  const breaks = quantileBreaks(zones.map(M.get))
  const visible = (z) => tiers.has(binOf(M.get(z), breaks)) && (segment === 'all' || z.dominant === segment)
  const shown = zones.filter(visible).sort((a, b) => a.value_rank - b.value_rank)
  const sel = zones.find((z) => z.zone === selected)
  const mine = zones.find((z) => z.zone === highlightZone)
  const segmentsSorted = [...d.segments].sort((a, b) => a.median_price - b.median_price)
  const filtered = tiers.size < STEPS.length || segment !== 'all'

  function toggleTier(i) {
    setTiers((t) => { const n = new Set(t); n.has(i) ? n.delete(i) : n.add(i); return n.size ? n : new Set(STEPS.map((_, j) => j)) })
  }
  function select(z) { setSelected(z.zone); setFlyTarget(z.outline?.length >= 3 ? z.outline : [z.lat, z.long]) }
  function reset() { setTiers(new Set(STEPS.map((_, i) => i))); setSegment('all'); setMeasure('ppsf') }

  return (
    <>
      <div className="page-head">
        <span className="kicker">Market intelligence</span>
        <h1>King County market map</h1>
        <p className="muted">{d.zones.length} price zones found by clustering {num(zones.reduce((s, z) => s + z.houses, 0))} real sales by location. Click a zone for its details.</p>
      </div>

      <div className="filter-bar">
        <div className="filter">
          <span className="label">Colour by</span>
          <div className="segmented" role="tablist" aria-label="Colour zones by">
            {Object.entries(MEASURES).map(([k, x]) => (
              <button key={k} role="tab" aria-selected={measure === k} className={measure === k ? 'on' : ''} onClick={() => setMeasure(k)}>{x.name}</button>
            ))}
          </div>
        </div>
        <label className="filter">
          <span className="label">Main kind of home</span>
          <select value={segment} onChange={(e) => setSegment(e.target.value)} aria-label="Filter by main kind of home">
            <option value="all">All segments</option>
            {d.segments.map((s) => <option key={s.segment} value={s.segment}>{s.segment}</option>)}
          </select>
        </label>
        {mine && <button className="btn secondary" onClick={() => select(mine)}><Icon name="pin" />Your estimate's zone</button>}
        <span className="filter-count"><span className="chip neutral">{shown.length} of {zones.length} zones</span>
          {filtered && <button className="link-btn" onClick={reset}><Icon name="reset" />Reset</button>}</span>
      </div>

      <div className="map-layout">
        <div className="card map-card">
          <div className="legend tiers" aria-label={`${M.name} tiers (click to show or hide)`}>
            {STEPS.map((c, i) => (
              <button key={c} className={`tier ${tiers.has(i) ? '' : 'off'}`} onClick={() => toggleTier(i)} aria-pressed={tiers.has(i)}
                title={`${TIER_NAMES[i]}: click to ${tiers.has(i) ? 'hide' : 'show'}`}>
                <i className="swatch" style={{ background: c }} />
                <span><b>{TIER_NAMES[i]}</b> {tierLabel(i, breaks, M.fmt)}</span>
              </button>
            ))}
          </div>
          <div className="map">
            <MapContainer bounds={zones.map((z) => [z.lat, z.long])} boundsOptions={{ padding: [24, 24] }} zoomSnap={0.25} scrollWheelZoom={false} style={{ height: '100%', width: '100%' }}>
              <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>'
                url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png" subdomains="abcd" />
              <FlyTo target={flyTarget} />
              {zones.map((z) => {
                const on = visible(z), isSel = z.zone === selected, isMine = z.zone === highlightZone
                const fill = STEPS[binOf(M.get(z), breaks)]
                const style = {
                  color: isSel ? '#142b49' : isMine ? '#f47230' : '#ffffff',
                  weight: isSel ? 3.5 : isMine ? 3 : 1.5, dashArray: isMine && !isSel ? '6 4' : null,
                  fillColor: on ? fill : '#c9d3e0', fillOpacity: on ? (isSel ? 0.85 : 0.62) : 0.12, opacity: on ? 1 : 0.4,
                }
                const tip = (
                  <MapTooltip sticky>
                    <b>Zone {z.zone}{isMine ? ' · your estimate' : ''}</b><br />
                    {M.name}: {M.fmt(M.get(z))}<br />Rank #{z.value_rank} of {zones.length}
                  </MapTooltip>
                )
                const events = { click: () => on && select(z) }
                return z.outline?.length >= 3
                  ? <Polygon key={z.zone} positions={z.outline} pathOptions={style} eventHandlers={events}>{tip}</Polygon>
                  : <CircleMarker key={z.zone} center={[z.lat, z.long]} radius={12} pathOptions={style} eventHandlers={events}>{tip}</CircleMarker>
              })}
            </MapContainer>
          </div>
          <p className="note">Zone outlines cover the area where each zone's sales are. Click a tier in the legend to show or hide it.{highlightZone != null && ' The dashed orange outline is the zone of your last estimate.'}</p>
        </div>

        <aside className="card side-panel">
          {sel ? <ZoneDetails z={sel} d={d} measure={measure} onClose={() => setSelected(null)} /> : (
            <div className="zone-empty">
              <div className="stat-icon"><Icon name="pin" /></div>
              <h2>Select a zone</h2>
              <p className="muted small">Click any zone on the map or in the ranking below to see its prices, typical homes and mix of property types.</p>
              <div className="zone-stats">
                <div><span className="label">County median price</span><b className="tabular">{money(d.zone_details?.county_median_price)}</b></div>
                <div><span className="label">County median $/sq ft</span><b className="tabular">${d.zone_details?.county_median_ppsf?.toFixed(0)}</b></div>
                <div><span className="label">Priciest zone</span><b className="tabular">${Math.max(...zones.map((z) => z.median_ppsf)).toFixed(0)}/sq ft</b></div>
                <div><span className="label">Most affordable zone</span><b className="tabular">${Math.min(...zones.map((z) => z.median_ppsf)).toFixed(0)}/sq ft</b></div>
              </div>
            </div>
          )}
        </aside>
      </div>

      <div className="card">
        <div className="card-head">
          <h2>Zone ranking</h2>
          <p className="muted small">Zones that match the filters, from highest to lowest price per sq ft. Click a row to show it on the map.</p>
        </div>
        <div className="table-wrap rank-wrap">
          <table className="rank-table">
            <thead><tr><th>Rank</th><th>Zone</th><th>Main zip codes</th><th className="num">Median price</th><th className="num">$/sq ft</th><th className="num">vs county</th><th className="num">Sales</th><th>Main kind of home</th></tr></thead>
            <tbody>
              {shown.map((z) => (
                <tr key={z.zone} className={`clickable ${z.zone === selected ? 'highlight' : ''}`} onClick={() => select(z)}
                  tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && select(z)}>
                  <td className="tabular">#{z.value_rank}</td>
                  <td><i className="swatch" style={{ background: STEPS[binOf(M.get(z), breaks)] }} /> Zone {z.zone}{z.zone === highlightZone && <span className="chip orange">Your estimate</span>}</td>
                  <td className="muted">{z.top_zipcodes?.join(', ')}</td>
                  <td className="num">{money(z.median_price)}</td>
                  <td className="num">${z.median_ppsf.toFixed(0)}</td>
                  <td className="num">{z.ppsf_vs_county_pct != null ? signedPct(z.ppsf_vs_county_pct, 0) : '–'}</td>
                  <td className="num">{num(z.houses)}</td>
                  <td>{z.dominant}</td>
                </tr>
              ))}
              {!shown.length && <tr><td colSpan={8} className="muted">No zones match these filters.</td></tr>}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2b">
        <div className="card">
          <div className="card-head">
            <h2>Market segments: median price</h2>
            <p className="muted small">5 kinds of homes found by K-Means on house features (not price).</p>
          </div>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={segmentsSorted} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }} barCategoryGap={8}>
              <CartesianGrid horizontal={false} stroke="var(--grid)" />
              <XAxis type="number" tickFormatter={moneyShort} tick={{ fill: 'var(--text-2)', fontSize: 12 }} stroke="var(--axis)" />
              <YAxis type="category" dataKey="segment" width={160} tick={{ fill: 'var(--text)', fontSize: 12 }} stroke="var(--axis)" tickLine={false} />
              <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
                content={<ChartTooltip title={(s) => s.segment}
                  rows={(s) => [['Median price', money(s.median_price)], ['Median $/sq ft', `$${s.median_ppsf.toFixed(0)}`], ['Share of sales', pct(s.share_pct)]]} />} />
              <Bar dataKey="median_price" fill="var(--accent)" radius={4} isAnimationActive={false}>
                <LabelList dataKey="median_price" position="right" formatter={moneyShort} style={{ fill: 'var(--text)', fontSize: 12 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="card">
          <div className="card-head"><h2>Segment profiles</h2><p className="muted small">Medians per segment, from the training sales.</p></div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Segment</th><th className="num">Share</th><th className="num">Size</th><th className="num">Lot</th><th className="num">Grade</th><th className="num">Age</th></tr></thead>
              <tbody>
                {segmentsSorted.map((s) => (
                  <tr key={s.segment}>
                    <td>{s.segment}</td><td className="num">{pct(s.share_pct, 0)}</td>
                    <td className="num">{num(s.median_sqft)} sq ft</td><td className="num">{num(s.median_lot)} sq ft</td>
                    <td className="num">{s.median_grade}</td><td className="num">{s.median_age} yrs</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </>
  )
}
