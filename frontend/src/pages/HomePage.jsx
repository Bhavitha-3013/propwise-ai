import { useEffect, useState } from 'react'
import { api } from '../api.js'
import Icon from '../components/Icons.jsx'

// All numbers on this page come from the backend (/api/v1/metrics and /api/v1/map).
function useHomeStats() {
  const [stats, setStats] = useState(null)
  useEffect(() => {
    Promise.all([api.metrics(), api.mapData()])
      .then(([m, map]) => setStats({
        sales: (m.train_rows ?? 0) + (m.test_rows ?? 0),
        coverage: m.price_ranges?.['test_coverage_calibrated_%'],
        r2: m.test_metrics?.R2,
        segments: map.segments?.length,
        zones: map.zones?.length,
      }))
      .catch(() => setStats({}))
  }, [])
  return stats
}

const show = (v, fmt = (x) => x) => (v === undefined || v === null ? '—' : fmt(v))

function HouseArt() {
  return (
    <svg className="house-art" viewBox="0 0 420 300" role="img" aria-label="Illustration of a modern house">
      <rect x="20" y="262" width="380" height="8" rx="4" fill="#1d3a60" />
      <rect x="60" y="130" width="180" height="132" rx="4" fill="#ffffff" />
      <path d="M44 138 150 64l106 74" fill="none" stroke="#19a99a" strokeWidth="12" strokeLinejoin="round" strokeLinecap="round" />
      <rect x="240" y="160" width="120" height="102" rx="4" fill="#e8eef7" />
      <rect x="232" y="148" width="136" height="14" rx="3" fill="#3478d4" />
      <rect x="84" y="160" width="44" height="40" rx="3" fill="#a9caf2" />
      <rect x="172" y="160" width="44" height="40" rx="3" fill="#a9caf2" />
      <path d="M106 160v40M84 180h44M194 160v40M172 180h44" stroke="#ffffff" strokeWidth="3" />
      <rect x="128" y="212" width="44" height="50" rx="3" fill="#142b49" />
      <circle cx="162" cy="238" r="3" fill="#19a99a" />
      <rect x="258" y="180" width="84" height="44" rx="3" fill="#a9caf2" />
      <path d="M300 180v44" stroke="#ffffff" strokeWidth="3" />
      <rect x="196" y="78" width="20" height="40" rx="2" fill="#1d3a60" />
      <circle cx="372" cy="226" r="22" fill="#19a99a" opacity=".85" />
      <rect x="369" y="240" width="6" height="22" fill="#1d3a60" />
      <circle cx="34" cy="232" r="16" fill="#19a99a" opacity=".6" />
      <rect x="31" y="242" width="6" height="20" fill="#1d3a60" />
    </svg>
  )
}

export default function HomePage({ onGo }) {
  const s = useHomeStats()

  const kpis = [
    ['database', 'Home sales analysed', s?.sales, (v) => v.toLocaleString('en-US'), ''],
    ['target', 'Price-range coverage (test set)', s?.coverage, (v) => `${v.toFixed(1)}%`, 'teal'],
    ['layers', 'Market segments', s?.segments, (v) => v, ''],
    ['pin', 'Price zones', s?.zones, (v) => v, 'teal'],
  ]

  const features = [
    ['estimate', 'bolt', 'Instant Property Valuation', 'Enter a few details and get an estimated sale price with a calibrated 90% price range.', ''],
    ['estimate', 'sparkle', 'Explainable AI with SHAP', 'See exactly which features pushed the price up or down, instead of trusting a black box.', 'teal'],
    ['compare', 'compare', 'Compare Multiple Properties', 'Put up to five homes side by side with their price ranges and top price drivers.', ''],
    ['map', 'map', 'Interactive Market Map', 'Explore price zones and market segments across King County on a live map.', 'teal'],
  ]

  return (
    <div className="home">
      <section className="hero-panel">
        <div className="hero-copy">
          <span className="eyebrow"><Icon name="sparkle" className="icon-svg" />AI-powered property valuation</span>
          <h1>Discover What Your Home Is <em>Really Worth.</em></h1>
          <p>AI-powered property valuation using machine learning, market insights and explainable AI.</p>
          <div className="btn-row">
            <button className="btn lg" onClick={() => onGo('estimate')}>Estimate Property Value <Icon name="arrow" /></button>
            <button className="btn light lg" onClick={() => onGo('model')}>Explore Model Insights</button>
          </div>
          <div className="hero-checks">
            <span><Icon name="check" />90% price range</span>
            <span><Icon name="check" />SHAP explanations</span>
            <span><Icon name="check" />Asking-price check</span>
          </div>
        </div>
        <div className="hero-visual">
          <HouseArt />
          <div className="float-card two">
            <span className="muted">Model accuracy (R², test set)</span>
            <b className="tabular">{s ? show(s.r2, (v) => v.toFixed(3)) : <span className="skeleton" />}</b>
          </div>
          <div className="float-card one">
            <span className="muted">Every estimate includes</span>
            <b>A 90% price range</b>
            <div className="bar"><span /></div>
          </div>
        </div>
      </section>

      <section className="stat-grid" aria-label="Project statistics">
        {kpis.map(([icon, label, value, fmt, tone]) => (
          <div key={label} className="stat-card">
            <div className={`stat-icon ${tone}`}><Icon name={icon} /></div>
            <div>
              <div className="v tabular">{s ? show(value, fmt) : <span className="skeleton" />}</div>
              <div className="l">{label}</div>
            </div>
          </div>
        ))}
      </section>

      <section className="stack">
        <div className="section-head">
          <span className="kicker">Features</span>
          <h2>Everything you need to value a property</h2>
          <p className="muted">From a single estimate to a full market view, every number comes from the trained model and real sales data.</p>
        </div>
        <div className="feature-grid">
          {features.map(([tab, icon, title, text, tone]) => (
            <button key={title} className="feature-card" onClick={() => onGo(tab)}>
              <div className={`stat-icon ${tone}`}><Icon name={icon} /></div>
              <h3>{title}</h3>
              <p>{text}</p>
              <span className="go">Open <Icon name="arrow" /></span>
            </button>
          ))}
        </div>
      </section>

      <section className="stack">
        <div className="section-head">
          <span className="kicker">How it works</span>
          <h2>From house details to a fair price in three steps</h2>
        </div>
        <div className="steps">
          <div className="step"><span className="step-num">1</span><h3>Enter property details</h3>
            <p>Choose the zip code and fill in size, rooms, grade, condition and year built.</p></div>
          <div className="step"><span className="step-num">2</span><h3>The ML model predicts the price</h3>
            <p>A stacked ensemble trained on real King County sales estimates the value and a calibrated 90% range.</p></div>
          <div className="step"><span className="step-num">3</span><h3>Explore the results</h3>
            <p>Read the price range, market segment and price zone, and see the SHAP factors behind the estimate.</p></div>
        </div>
      </section>

      <section className="cta-band">
        <div>
          <h2>Ready to value a property?</h2>
          <p className="muted">The example house is already filled in, so you can see a full result in one click.</p>
        </div>
        <button className="btn lg" onClick={() => onGo('estimate')}>Estimate Property Value <Icon name="arrow" /></button>
      </section>
    </div>
  )
}
