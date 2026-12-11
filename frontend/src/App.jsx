import { useEffect, useState } from 'react'
import { api } from './api.js'
import { EXAMPLE_HOUSE } from './houseOptions.js'
import EstimatePage from './pages/EstimatePage.jsx'
import ComparePage, { MAX_COMPARE } from './pages/ComparePage.jsx'
import DashboardPage from './pages/DashboardPage.jsx'
import MapPage from './pages/MapPage.jsx'

const TABS = [
  ['estimate', 'Estimate'],
  ['compare', 'Compare'],
  ['map', 'Market map'],
  ['model', 'Model performance'],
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
  const [tab, setTab] = useState('estimate')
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
        <div className="brand"><img src="/favicon.svg" alt="" />PropWise AI</div>
        <nav className="tabs">
          {TABS.map(([id, name]) => (
            <button key={id} className={`tab ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}>
              {name}{id === 'compare' && compareList.length > 0 ? ` (${compareList.length})` : ''}
            </button>
          ))}
        </nav>
        <div className="status" title={health.detail ?? ''}>
          <span className={`dot ${health.status === 'ok' ? 'ok' : health.status === 'error' ? 'bad' : ''}`} />
          {health.status === 'ok' ? 'API connected' : health.status === 'error' ? 'API not reachable' : 'Connecting…'}
        </div>
      </header>
      <main>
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
            onRemove={removeAt} onClear={() => setCompareList([])} />
        )}
        {tab === 'map' && <MapPage highlightZone={result?.prediction.zone.zone_id} />}
        {tab === 'model' && <DashboardPage />}
      </main>
    </>
  )
}
