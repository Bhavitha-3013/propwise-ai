import { useEffect, useState } from 'react'
import { api, IS_REMOTE } from './api.js'
import { EXAMPLE_HOUSE } from './houseOptions.js'
import EstimatePage from './pages/EstimatePage.jsx'
import ComparePage, { EXAMPLE_SET, MAX_COMPARE } from './pages/ComparePage.jsx'
import DashboardPage from './pages/DashboardPage.jsx'
import MapPage from './pages/MapPage.jsx'
import HomePage from './pages/HomePage.jsx'
import Icon from './components/Icons.jsx'

const TABS = [
  ['home', 'Home', 'home'],
  ['estimate', 'Estimate', 'estimate'],
  ['compare', 'Compare', 'compare'],
  ['map', 'Market Map', 'map'],
  ['model', 'Model Performance', 'chart'],
]

// Keep the comparison list after a page refresh
function useStoredList(key) {
  const [list, setList] = useState(() => {
    try { return JSON.parse(localStorage.getItem(key)) ?? [] } catch { return [] }
  })
  useEffect(() => { localStorage.setItem(key, JSON.stringify(list)) }, [key, list])
  return [list, setList]
}

export default function App() {
  const [tab, setTabState] = useState('home')
  const [menuOpen, setMenuOpen] = useState(false)
  const setTab = (t) => { setTabState(t); setMenuOpen(false); if (typeof window.scrollTo === 'function') try { window.scrollTo({ top: 0, behavior: 'smooth' }) } catch { /* ignore */ } }
  const [house, setHouse] = useState(EXAMPLE_HOUSE)
  const [result, setResult] = useState(null)
  const [meta, setMeta] = useState(null)
  const [health, setHealth] = useState({ status: 'checking' })
  const [compareList, setCompareList] = useStoredList('propwise-compare')

  const [mapSegment, setMapSegment] = useState('all')
  const [attempt, setAttempt] = useState(0)

  // Check the API. The deployed free server sleeps when unused, so keep trying for about 2 minutes
  // while it wakes up (showing "Waking up the server…") instead of failing straight away.
  useEffect(() => {
    let cancelled = false, timer
    let tries = 0
    const check = () => {
      api.health()
        .then((h) => {
          if (cancelled) return
          if (h.status === 'ok') { setHealth(h); api.meta().then((m) => !cancelled && setMeta(m)).catch(() => {}) }
          else setHealth({ status: 'error', detail: h.detail })
        })
        .catch((e) => {
          if (cancelled) return
          if (IS_REMOTE && tries++ < 24) { setHealth({ status: 'waking' }); timer = setTimeout(check, 5000) }
          else setHealth({ status: 'error', detail: e.message })
        })
    }
    check()
    return () => { cancelled = true; clearTimeout(timer) }
  }, [attempt])
  const ready = health.status === 'ok'
  const go = (t, opts = {}) => { if (t === 'map') setMapSegment(opts.segment ?? 'all'); setTab(t) }

  function addToCompare(label, h) {
    setCompareList((list) => [...list, { label, house: h }].slice(-MAX_COMPARE))
    setTab('compare')
  }

  const removeAt = (i) => setCompareList((list) => list.filter((_, j) => j !== i))

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <button className="brand" onClick={() => setTab('home')} aria-label="PropWise AI home">
            <span className="brand-mark"><Icon name="home" /></span>
            <span>PropWise <span className="ai">AI</span></span>
          </button>
          <nav className={`tabs ${menuOpen ? 'open' : ''}`}>
            {TABS.map(([id, name, icon]) => (
              <button key={id} className={`tab ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}
                aria-current={tab === id ? 'page' : undefined}>
                <Icon name={icon} />{name}
                {id === 'compare' && compareList.length > 0 && <span className="count">{compareList.length}</span>}
              </button>
            ))}
          </nav>
          <div className="status" title={health.detail ?? ''}>
            <span className={`dot ${health.status === 'ok' ? 'ok' : health.status === 'error' ? 'bad' : 'wait'}`} />
            <span className="status-text">{health.status === 'ok' ? 'API connected' : health.status === 'error' ? 'API not reachable' : health.status === 'waking' ? 'Waking up server…' : 'Connecting…'}</span>
          </div>
          <button className="menu-btn" onClick={() => setMenuOpen((o) => !o)} aria-label="Menu" aria-expanded={menuOpen}>
            <Icon name={menuOpen ? 'close' : 'menu'} />
          </button>
        </div>
      </header>
      <main>
        {tab === 'home' && <HomePage onGo={go} ready={ready} />}
        {health.status === 'error' && (
          <div className="error" role="alert">
            {IS_REMOTE
              ? <>The PropWise server is not responding right now ({health.detail ?? 'no answer'}). </>
              : <>{health.detail ?? 'The API is not ready.'} Start the backend in another Command Prompt:
                <code> uvicorn backend.app.main:app --reload</code>, then refresh this page. </>}
            <button className="link-btn" onClick={() => setAttempt((n) => n + 1)}>Try again</button>
          </div>
        )}
        {tab !== 'home' && !ready && health.status !== 'error' && (
          <div className="waking card" role="status">
            <span className="spinner" aria-hidden="true" />
            <div>
              <h2>{health.status === 'waking' ? 'Waking up the server…' : 'Connecting to the model…'}</h2>
              <p className="muted small">The free cloud server sleeps when nobody uses it and takes up to a minute to start. This page loads by itself as soon as it is ready.</p>
            </div>
          </div>
        )}
        {(ready || health.status === 'error') && <>
        {tab === 'estimate' && (
          <EstimatePage house={house} setHouse={setHouse} meta={meta} result={result}
            setResult={setResult} onAddToCompare={addToCompare} />
        )}
        {tab === 'compare' && (
          <ComparePage items={compareList} goToEstimate={() => setTab('estimate')}
            onRemove={removeAt} onClear={() => setCompareList([])}
            onLoadExample={() => setCompareList(EXAMPLE_SET)} />
        )}
        {tab === 'map' && <MapPage key={mapSegment} initialSegment={mapSegment} highlightZone={result?.prediction.zone.zone_id} />}
        {tab === 'model' && <DashboardPage />}
        </>}
      </main>
      <footer className="footer">
        <div className="footer-inner">
          <span className="brand"><span className="brand-mark"><Icon name="home" /></span>PropWise AI</span>
          <span>© 2026 Bhavitha · Built with XGBoost, SHAP, FastAPI &amp; React</span>
          <a href="https://github.com/Bhavitha-3013/propwise-ai" target="_blank" rel="noreferrer"><Icon name="github" />GitHub</a>
        </div>
      </footer>
    </>
  )
}
