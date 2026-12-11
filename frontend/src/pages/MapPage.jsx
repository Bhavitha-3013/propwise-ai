import { useEffect, useState } from 'react'
import { CircleMarker, MapContainer, TileLayer, Tooltip as MapTooltip } from 'react-leaflet'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { money, moneyShort, num, pct } from '../format.js'
import ChartTooltip from '../components/ChartTooltip.jsx'

// One blue hue, light -> dark = cheaper -> pricier per sq ft (5 equal-count bins)
const STEPS = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']

export function quantileBreaks(values, n = STEPS.length) {
  const s = [...values].sort((a, b) => a - b)
  return Array.from({ length: n - 1 }, (_, i) => s[Math.floor(((i + 1) * s.length) / n)])
}
export const binOf = (v, breaks) => breaks.filter((b) => v >= b).length

function binLabel(i, breaks) {
  if (i === 0) return `under $${breaks[0].toFixed(0)}`
  if (i === breaks.length) return `$${breaks[i - 1].toFixed(0)}+`
  return `$${breaks[i - 1].toFixed(0)}–${breaks[i].toFixed(0)}`
}

export default function MapPage({ highlightZone }) {
  const [d, setD] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { api.mapData().then(setD).catch((e) => setError(e.message)) }, [])

  if (error) return <div className="error" role="alert">{error}</div>
  if (!d) return <div className="empty">Loading map data…</div>

  const breaks = quantileBreaks(d.zones.map((z) => z.median_ppsf))
  const maxHouses = Math.max(...d.zones.map((z) => z.houses))
  const segments = [...d.segments].sort((a, b) => a.median_price - b.median_price)

  return (
    <>
      <div className="page-head">
        <h1>King County market map</h1>
        <p className="muted">30 price zones found by clustering sale locations (K-Means). Darker = higher price per sq ft; bigger = more sales.</p>
      </div>

      <div className="card">
        <div className="legend" aria-label="Median price per square foot">
          {STEPS.map((c, i) => (
            <span key={c}><i className="swatch" style={{ background: c }} />{binLabel(i, breaks)} /sq ft</span>
          ))}
          {highlightZone != null && (
            <span><i className="swatch" style={{ border: '3px solid #ec4647', background: 'transparent' }} />Your last estimate's zone</span>
          )}
        </div>
        <div className="map">
          <MapContainer bounds={d.zones.map((z) => [z.lat, z.long])} boundsOptions={{ padding: [20, 20] }} zoomSnap={0.25} scrollWheelZoom style={{ height: '100%', width: '100%' }}>
            <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
            {d.zones.map((z) => {
              const mine = z.zone === highlightZone
              return (
                <CircleMarker key={z.zone} center={[z.lat, z.long]} radius={7 + 15 * Math.sqrt(z.houses / maxHouses)}
                  pathOptions={{ color: mine ? '#ec4647' : '#ffffff', weight: mine ? 4 : 2, fillColor: STEPS[binOf(z.median_ppsf, breaks)], fillOpacity: 0.85 }}>
                  <MapTooltip>
                    <b>Zone {z.zone}{mine ? ' (your estimate)' : ''}</b><br />
                    Median price: {money(z.median_price)}<br />
                    Median $/sq ft: ${z.median_ppsf.toFixed(0)}<br />
                    Value rank: #{z.value_rank} of {d.zones.length}<br />
                    Sales: {num(z.houses)}
                  </MapTooltip>
                </CircleMarker>
              )
            })}
          </MapContainer>
        </div>
        <p className="note">Hover a circle for details. Map tiles need an internet connection.</p>
      </div>

      <div className="grid-2" style={{ gridTemplateColumns: '1fr 1.2fr' }}>
        <div className="card">
          <div className="card-head">
            <h2>Market segments: median price</h2>
            <p className="muted small">5 kinds of homes found by K-Means on house features (not price).</p>
          </div>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={segments} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }} barCategoryGap={8}>
              <CartesianGrid horizontal={false} stroke="var(--grid)" />
              <XAxis type="number" tickFormatter={moneyShort} tick={{ fill: 'var(--text-2)', fontSize: 12 }} stroke="var(--axis)" />
              <YAxis type="category" dataKey="segment" width={170} tick={{ fill: 'var(--text)', fontSize: 13 }} stroke="var(--axis)" tickLine={false} />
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
          <h2>Segment profiles</h2>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Segment</th><th className="num">Share</th><th className="num">Size</th><th className="num">Lot</th><th className="num">Grade</th><th className="num">Age</th></tr></thead>
              <tbody>
                {segments.map((s) => (
                  <tr key={s.segment}>
                    <td>{s.segment}</td><td className="num">{pct(s.share_pct, 0)}</td>
                    <td className="num">{num(s.median_sqft)} sq ft</td><td className="num">{num(s.median_lot)} sq ft</td>
                    <td className="num">{s.median_grade}</td><td className="num">{s.median_age} yrs</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Medians per segment, from the 17,289 training sales.</p>
        </div>
      </div>
    </>
  )
}
