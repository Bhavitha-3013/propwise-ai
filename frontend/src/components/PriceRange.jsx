import { moneyShort } from '../format.js'

// A horizontal bar showing the 90% price range, the estimate, and optionally an asking price.
export default function PriceRange({ low, high, predicted, asking }) {
  const values = [low, high, predicted, asking].filter((v) => v != null)
  const pad = (high - low) * 0.15
  const min = Math.min(...values) - pad
  const max = Math.max(...values) + pad
  const x = (v) => `${(100 * (v - min)) / (max - min)}%`
  return (
    <div className="range" role="img"
      aria-label={`90% price range ${moneyShort(low)} to ${moneyShort(high)}, estimate ${moneyShort(predicted)}`}>
      <div className="range-track">
        <div className="range-band" style={{ left: x(low), width: `calc(${x(high)} - ${x(low)})` }} />
        <div className="range-marker" style={{ left: x(predicted) }} title={`Estimate ${moneyShort(predicted)}`} />
        {asking != null && <div className="range-marker asking" style={{ left: x(asking) }} title={`Asking ${moneyShort(asking)}`} />}
      </div>
      <div className="range-labels tabular">
        <span>Low {moneyShort(low)}</span>
        <span>High {moneyShort(high)}</span>
      </div>
      <div className="legend">
        <span><i className="swatch" style={{ background: 'var(--seq-2)' }} />90% price range</span>
        <span><i className="swatch" style={{ background: 'var(--seq-6)', width: 4 }} />Estimate</span>
        {asking != null && <span><i className="swatch" style={{ background: 'var(--text)', width: 4 }} />Asking price</span>}
      </div>
    </div>
  )
}
