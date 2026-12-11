import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import ChartTooltip from './ChartTooltip.jsx'
import { money, signedPct } from '../format.js'

// Turns the API's effects into chart rows, and works out the price after each step
// (effects multiply: average price × (1 + e1) × (1 + e2) × ...).
export function shapRows(effects, baseline) {
  let running = baseline
  return effects.map((e) => {
    running *= 1 + e.effect_pct / 100
    return { ...e, direction: e.effect_pct >= 0 ? 'up' : 'down', priceAfter: running }
  })
}

export default function ShapChart({ effects, baseline, predicted }) {
  const rows = shapRows(effects, baseline)
  const extent = Math.max(5, ...rows.map((r) => Math.abs(r.effect_pct)))
  const lim = Math.ceil(extent / 10) * 10
  return (
    <div style={{ display: 'grid', gap: 10 }}>
      <div className="legend">
        <span><i className="swatch" style={{ background: 'var(--up)' }} />Raises the price</span>
        <span><i className="swatch" style={{ background: 'var(--down)' }} />Lowers the price</span>
      </div>
      <ResponsiveContainer width="100%" height={36 * rows.length + 40}>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 8 }} barCategoryGap={6}>
          <CartesianGrid horizontal={false} stroke="var(--grid)" />
          <XAxis type="number" domain={[-lim, lim]} ticks={[-lim, -lim / 2, 0, lim / 2, lim]} tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}%`}
            tick={{ fill: 'var(--text-2)', fontSize: 12 }} stroke="var(--axis)" />
          <YAxis type="category" dataKey="feature" width={190} tick={{ fill: 'var(--text)', fontSize: 13 }}
            stroke="var(--axis)" tickLine={false} />
          <ReferenceLine x={0} stroke="var(--axis)" />
          <Tooltip cursor={{ fill: 'var(--accent-soft)' }}
            content={<ChartTooltip title={(d) => d.feature}
              rows={(d) => [['Effect', signedPct(d.effect_pct)], ['Price after this step', money(d.priceAfter)]]} />} />
          <Bar dataKey="effect_pct" radius={4} isAnimationActive={false}>
            {rows.map((r) => <Cell key={r.feature} fill={r.direction === 'up' ? 'var(--up)' : 'var(--down)'} />)}
            <LabelList dataKey="effect_pct" position="right" formatter={(v) => signedPct(v)}
              style={{ fill: 'var(--text)', fontSize: 12 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="note">
        Starts from the model's price for an average King County house ({money(baseline)}); the effects
        multiply to give this house's estimate ({money(predicted)}). Values are SHAP contributions.
      </p>
    </div>
  )
}
