// Small helpers for showing numbers the same way everywhere.
const usd0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 })

export const money = (v) => (v == null ? '–' : usd0.format(v))

// $624,700 -> "$625K", $1,250,000 -> "$1.25M"
export function moneyShort(v) {
  if (v == null) return '–'
  if (Math.abs(v) >= 1e6) return `$${(v / 1e6).toFixed(2).replace(/\.?0+$/, '')}M`
  if (Math.abs(v) >= 1e3) return `$${Math.round(v / 1e3)}K`
  return `$${Math.round(v)}`
}

export const pct = (v, digits = 1) => (v == null ? '–' : `${v.toFixed(digits)}%`)

export const signedPct = (v, digits = 1) => (v == null ? '–' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}%`)

export const num = (v) => (v == null ? '–' : v.toLocaleString('en-US'))
