// Under-priced / fair / over-priced badge. Colour is never the only signal:
// each verdict also has its own icon and a text label.
const ICONS = { under_priced: '↓', fair: '✓', over_priced: '↑' }

export default function AssessBadge({ verdict, label }) {
  return (
    <span className={`badge ${verdict}`} data-testid="assess-badge">
      <span className="icon" aria-hidden="true">{ICONS[verdict]}</span>
      {label}
    </span>
  )
}
