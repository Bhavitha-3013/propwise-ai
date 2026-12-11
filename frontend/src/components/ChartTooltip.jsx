// One tooltip style for every chart: a title line, then "label: value" rows.
export default function ChartTooltip({ active, payload, title, rows }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="chart-tooltip">
      <div className="t">{title(d)}</div>
      {rows(d).map(([k, v]) => (
        <div key={k}>
          <span className="muted">{k}: </span>
          <span className="tabular">{v}</span>
        </div>
      ))}
    </div>
  )
}
