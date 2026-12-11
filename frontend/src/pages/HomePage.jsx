import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { EXAMPLE_HOUSE } from '../houseOptions.js'
import { moneyShort, money } from '../format.js'
import Icon from '../components/Icons.jsx'

// Every number on this page comes from the backend (/metrics, /map and a live /predict call).
function useHomeData(ready) {
  const [data, setData] = useState(null)
  useEffect(() => {
    if (!ready) return
    let cancelled = false
    Promise.allSettled([api.metrics(), api.mapData(), api.predict(EXAMPLE_HOUSE)]).then(([m, map, pred]) => {
      if (cancelled) return
      const mm = m.value ?? {}
      setData({
        sales: mm.train_rows != null ? mm.train_rows + mm.test_rows : undefined,
        r2: mm.test_metrics?.R2,
        mape: mm.test_metrics?.MAPE,
        coverage: mm.price_ranges?.['test_coverage_calibrated_%'],
        model: mm.model,
        segments: map.value?.segments ?? [],
        zones: map.value?.zones?.length,
        example: pred.value,
      })
    })
    return () => { cancelled = true }
  }, [ready])
  return data
}

const show = (v, fmt = (x) => x) => (v === undefined || v === null ? '—' : fmt(v))

// Hero illustration: a modern two-storey home at dusk, drawn in the site's palette
function HouseScene() {
  return (
    <svg className="house-art" viewBox="0 0 460 300" role="img" aria-label="Illustration of a modern family home">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1d3a60" /><stop offset="1" stopColor="#24507f" />
        </linearGradient>
        <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#ffe7a8" /><stop offset="1" stopColor="#f6c35b" />
        </linearGradient>
        <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#ffffff" /><stop offset="1" stopColor="#e8eef7" />
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="460" height="300" rx="18" fill="url(#sky)" />
      <circle cx="390" cy="58" r="22" fill="#ffe7a8" opacity=".9" />
      {/* city skyline in the distance */}
      <g fill="#2d5e93" opacity=".75">
        <rect x="18" y="128" width="26" height="110" /><rect x="48" y="104" width="20" height="134" /><rect x="72" y="142" width="30" height="96" />
        <rect x="350" y="120" width="22" height="118" /><rect x="376" y="98" width="28" height="140" /><rect x="408" y="136" width="34" height="102" />
      </g>
      <g fill="#7fb2ea" opacity=".5">
        <rect x="52" y="112" width="4" height="4" /><rect x="60" y="112" width="4" height="4" /><rect x="52" y="124" width="4" height="4" />
        <rect x="382" y="108" width="4" height="4" /><rect x="392" y="108" width="4" height="4" /><rect x="382" y="120" width="4" height="4" />
      </g>
      {/* lawn */}
      <path d="M0 238h460v44a18 18 0 0 1-18 18H18A18 18 0 0 1 0 282Z" fill="#19a99a" />
      <path d="M0 238h460v10H0z" fill="#148f83" />
      {/* main volume */}
      <rect x="120" y="120" width="150" height="118" fill="url(#wall)" />
      <path d="M108 124 195 70l87 54" fill="#142b49" />
      <path d="M108 124 195 70l87 54" fill="none" stroke="#0e2036" strokeWidth="6" strokeLinejoin="round" />
      {/* side wing with flat roof */}
      <rect x="270" y="150" width="96" height="88" fill="#dfe7f2" />
      <rect x="262" y="142" width="112" height="10" rx="2" fill="#3478d4" />
      {/* windows (lit) */}
      <rect x="138" y="138" width="44" height="34" rx="2" fill="url(#glass)" />
      <rect x="206" y="138" width="44" height="34" rx="2" fill="url(#glass)" />
      <path d="M160 138v34M228 138v34" stroke="#fff" strokeWidth="2" />
      <rect x="282" y="166" width="72" height="40" rx="2" fill="url(#glass)" />
      <path d="M306 166v40M330 166v40" stroke="#fff" strokeWidth="2" />
      {/* door */}
      <rect x="176" y="188" width="36" height="50" rx="2" fill="#3478d4" />
      <circle cx="205" cy="214" r="2.5" fill="#fff" />
      <rect x="170" y="236" width="48" height="5" rx="2" fill="#c9d3e0" />
      {/* path */}
      <path d="M180 241h28l14 59h-56Z" fill="#e8eef7" opacity=".85" />
      {/* trees */}
      <circle cx="92" cy="204" r="24" fill="#0f7a6f" /><circle cx="78" cy="216" r="16" fill="#148f83" />
      <rect x="89" y="220" width="6" height="20" fill="#0e2036" />
      <circle cx="398" cy="210" r="20" fill="#0f7a6f" /><rect x="395" y="222" width="6" height="18" fill="#0e2036" />
      {/* hedge */}
      <rect x="270" y="230" width="96" height="10" rx="5" fill="#0f7a6f" />
    </svg>
  )
}

// Small illustrations for the five market segments the model found
const SEGMENT_ART = {
  'Classic city homes': (
    <><rect x="14" y="30" width="36" height="30" fill="#fff" /><path d="M10 32 32 14l22 18" fill="#142b49" /><rect x="20" y="38" width="9" height="9" fill="#a9caf2" /><rect x="35" y="38" width="9" height="9" fill="#a9caf2" /><rect x="27" y="48" width="10" height="12" fill="#3478d4" /><rect x="56" y="24" width="20" height="36" fill="#dfe7f2" /><rect x="60" y="30" width="5" height="5" fill="#a9caf2" /><rect x="67" y="30" width="5" height="5" fill="#a9caf2" /></>
  ),
  'New urban townhomes': (
    <><rect x="10" y="22" width="20" height="38" fill="#fff" /><rect x="30" y="16" width="20" height="44" fill="#e8eef7" /><rect x="50" y="22" width="20" height="38" fill="#fff" /><rect x="8" y="19" width="64" height="4" fill="#3478d4" /><g fill="#a9caf2"><rect x="14" y="28" width="12" height="8" /><rect x="34" y="24" width="12" height="8" /><rect x="54" y="28" width="12" height="8" /></g><g fill="#142b49"><rect x="16" y="46" width="8" height="14" /><rect x="36" y="46" width="8" height="14" /><rect x="56" y="46" width="8" height="14" /></g></>
  ),
  'Upscale suburban': (
    <><rect x="8" y="32" width="44" height="28" fill="#fff" /><path d="M4 34 30 16l26 18" fill="#142b49" /><rect x="52" y="40" width="24" height="20" fill="#dfe7f2" /><rect x="50" y="37" width="28" height="4" fill="#3478d4" /><rect x="14" y="38" width="12" height="9" fill="#ffe7a8" /><rect x="34" y="38" width="12" height="9" fill="#ffe7a8" /><rect x="56" y="45" width="16" height="10" fill="#ffe7a8" /><rect x="25" y="49" width="10" height="11" fill="#3478d4" /></>
  ),
  'Affordable outer suburbs': (
    <><rect x="18" y="34" width="44" height="26" fill="#fff" /><path d="M14 36 40 20l26 16" fill="#3478d4" /><rect x="24" y="40" width="10" height="9" fill="#a9caf2" /><rect x="46" y="40" width="10" height="9" fill="#a9caf2" /><rect x="35" y="47" width="9" height="13" fill="#142b49" /><circle cx="70" cy="50" r="7" fill="#19a99a" /></>
  ),
  'Rural & acreage': (
    <><path d="M0 52c20-8 60-8 80 0v8H0Z" fill="#19a99a" /><rect x="44" y="30" width="26" height="22" fill="#fff" /><path d="M41 32 57 20l16 12" fill="#142b49" /><rect x="51" y="40" width="8" height="12" fill="#3478d4" /><circle cx="16" cy="36" r="10" fill="#0f7a6f" /><rect x="15" y="42" width="3" height="10" fill="#142b49" /><circle cx="30" cy="40" r="7" fill="#148f83" /></>
  ),
}

function SegmentArt({ name }) {
  return (
    <svg className="seg-art" viewBox="0 0 80 60" aria-hidden="true">
      <rect width="80" height="60" fill="#eaf2fc" />
      {SEGMENT_ART[name] ?? SEGMENT_ART['Affordable outer suburbs']}
    </svg>
  )
}

export default function HomePage({ onGo, ready = true }) {
  const s = useHomeData(ready)
  const ex = s?.example

  const kpis = [
    ['database', 'Real home sales analysed', s?.sales, (v) => v.toLocaleString('en-US'), ''],
    ['target', 'R² on unseen test homes', s?.r2, (v) => v.toFixed(3), 'teal'],
    ['chart', 'Average error (MAPE, test set)', s?.mape, (v) => `${v.toFixed(1)}%`, ''],
    ['check', 'Real prices inside the 90% range', s?.coverage, (v) => `${v.toFixed(1)}%`, 'teal'],
  ]

  const features = [
    ['estimate', 'bolt', 'Instant valuation', 'Get an estimated sale price with a calibrated 90% price range from a few property details.', ''],
    ['estimate', 'sparkle', 'Explainable AI (SHAP)', 'See which features pushed the price up or down, instead of trusting a black box.', 'teal'],
    ['estimate', 'target', 'Asking-price check', 'Find out whether a listing price is under-priced, fair or over-priced for that home.', ''],
    ['compare', 'compare', 'Side-by-side comparison', 'Compare up to five homes, with the differences that matter highlighted.', 'teal'],
    ['map', 'map', 'Interactive market map', `Explore ${s?.zones ?? 30} price zones and the kinds of homes in each across King County.`, ''],
    ['model', 'chart', 'Transparent model analytics', 'R², MAE, RMSE, actual-vs-predicted and residuals from the real test set.', 'teal'],
  ]

  const segments = [...(s?.segments ?? [])].sort((a, b) => a.median_price - b.median_price)

  return (
    <div className="home">
      <section className="hero-panel">
        <div className="hero-copy">
          <span className="eyebrow"><Icon name="sparkle" className="icon-svg" />AI-powered property valuation</span>
          <h1>Discover What Your Home Is <em>Really Worth.</em></h1>
          <p>Machine-learning price estimates with a calibrated range, market insight and a clear explanation of every number.</p>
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
          <HouseScene />
          <div className="float-card two">
            <span className="muted">Model accuracy (R², test set)</span>
            <b className="tabular">{s ? show(s.r2, (v) => v.toFixed(3)) : <span className="skeleton" />}</b>
          </div>
          <div className="float-card one live">
            <span className="live-tag"><i />Live estimate · example home, zip {EXAMPLE_HOUSE.zipcode}</span>
            <b className="tabular">{ex ? money(ex.predicted_price) : <span className="skeleton" />}</b>
            <span className="muted tabular">{ex ? `90% range ${moneyShort(ex.price_range_90[0])} – ${moneyShort(ex.price_range_90[1])}` : '3 bed · 2,000 sq ft'}</span>
            <div className="bar"><span /></div>
          </div>
        </div>
      </section>

      <section className="stat-grid" aria-label="Live model statistics">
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
        <div className="feature-grid six">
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
          <span className="kicker">The market</span>
          <h2>Five kinds of homes across King County</h2>
          <p className="muted">Market segments the model discovered from the training sales by clustering house features. Prices are medians from the data.</p>
        </div>
        <div className="segment-grid">
          {(segments.length ? segments : Array.from({ length: 5 }, (_, i) => ({ segment: `s${i}`, loading: true }))).map((g) => (
            <button key={g.segment} className="segment-card" onClick={() => !g.loading && onGo('map', { segment: g.segment })} disabled={g.loading}>
              <SegmentArt name={g.segment} />
              <div className="segment-body">
                <h3>{g.loading ? <span className="skeleton" /> : g.segment}</h3>
                <span className="seg-price tabular">{g.loading ? '' : moneyShort(g.median_price)}</span>
                {!g.loading && <span className="small muted tabular">${Math.round(g.median_ppsf)}/sq ft · {Math.round(g.share_pct)}% of sales</span>}
              </div>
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
            <p>A stacked ensemble (LightGBM, XGBoost and Ridge) trained on real King County sales estimates the value and a calibrated 90% range.</p></div>
          <div className="step"><span className="step-num">3</span><h3>Explore the results</h3>
            <p>Read the price range, market segment and price zone, see the SHAP factors behind the estimate, then compare or map it.</p></div>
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
