import { useEffect, useState } from 'react'
import { api } from './api.js'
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

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setHealth({ status: 'error', detail: e.message }))
    api.meta().then(setMeta).catch(() => {})
  }, [])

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
            <span className={`dot ${health.status === 'ok' ? 'ok' : health.status === 'error' ? 'bad' : ''}`} />
            <span className="status-text">{health.status === 'ok' ? 'API connected' : health.status === 'error' ? 'API not reachable' : 'Connecting…'}</span>
          </div>
          <button className="menu-btn" onClick={() => setMenuOpen((o) => !o)} aria-label="Menu" aria-expanded={menuOpen}>
            <Icon name={menuOpen ? 'close' : 'menu'} />
          </button>
        </div>
      </header>
      <main>
        {tab === 'home' && <HomePage onGo={setTab} />}
        {health.status === 'error' && (
          <div className="error" role="alert">
            {health.detail ?? 'The API is not ready.'} Start the backend in another Command Prompt:
            <code> uvicorn backend.app.main:app --reload</code>, then refresh this page.
          </div>
        )}
        {tab === 'estimate' && (
          <EstimatePage house={house} setHouse={setHouse} meta={meta} result={result}
            setResult={setResult} onAddToCompare={addToCompare} />
        )}
        {tab === 'compare' && (
          <ComparePage items={compareList} goToEstimate={() => setTab('estimate')}
            onRemove={removeAt} onClear={() => setCompareList([])}
            onLoadExample={() => setCompareList(EXAMPLE_SET)} />
        )}
        {tab === 'map' && <MapPage highlightZone={result?.prediction.zone.zone_id} />}
        {tab === 'model' && <DashboardPage />}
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
