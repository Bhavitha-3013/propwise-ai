# frontend/ (Stage 8): the PropWise AI dashboard

A **React** website (built with **Vite**, charts with **Recharts**, map with **Leaflet**) that
talks to the FastAPI backend. It contains no ML code: every number comes from the API.

| Page | What it shows | API used |
|---|---|---|
| **Estimate** | house form → price, 90% range bar, $/sq ft, segment, price zone; asking-price check with an under / fair / over badge; "Why this price?" SHAP chart | `/predict`, `/explain`, `/assess`, `/meta` |
| **Compare** | up to 5 saved houses side by side, a price chart with range whiskers, and each house's top price drivers | `/compare` |
| **Market map** | the 30 price zones on an OpenStreetMap map (darker = pricier per sq ft), your last estimate's zone, segment profiles | `/map` |
| **Model performance** | test accuracy, model comparison, price-range coverage, stacking weights | `/metrics` |

## Run it (Windows Command Prompt)

You need **Node.js 22 LTS or newer** (https://nodejs.org → "LTS" installer, keep the default
options). Check with `node --version`.

You need **two** Command Prompt windows, because the backend and the frontend are two programs.

**Window 1: the API** (from the project root):
```
cd C:\Projects\propwise-ai
.venv\Scripts\activate
uvicorn backend.app.main:app --reload
```

**Window 2: the website**:
```
cd C:\Projects\propwise-ai\frontend
npm install
npm run dev
```
`npm install` downloads the JavaScript libraries into `node_modules` (first time only, 1-2 min).
Then open **http://localhost:5173**. Press **Ctrl + C** in each window to stop.

## Other commands (inside `frontend/`)

| Command | What it does |
|---|---|
| `npm test` | run the 10 frontend tests (Vitest + Testing Library; the API is faked) |
| `npm run build` | make the production version in `dist/` (used for deployment in Stage 9) |
| `npm run preview` | serve that production build at http://localhost:4173 (the API must be running) |

## How it connects to the API

During development, the browser only talks to `localhost:5173`. Vite forwards every `/api/...`
and `/health` request to `http://127.0.0.1:8000` (see `vite.config.js`), so there are no CORS
problems. For a deployed site, set `VITE_API_URL` to the backend's address before `npm run build`.

## Files

```
frontend/
├── index.html              the single HTML page React draws into
├── vite.config.js          dev server, API proxy, test settings
├── package.json            libraries + npm scripts (package-lock.json pins exact versions)
└── src/
    ├── main.jsx            starts React
    ├── App.jsx             top bar, tabs, API status, shared state (current house, compare list)
    ├── api.js              every call to the backend + readable error messages
    ├── format.js           $ and % formatting
    ├── houseOptions.js     example house, grade/condition/view labels
    ├── styles.css          all styling, light + dark mode (follows your Windows setting)
    ├── components/         HouseForm, PriceRange, AssessBadge, ShapChart, ChartTooltip
    ├── pages/              EstimatePage, ComparePage, MapPage, DashboardPage
    └── tests/              Vitest tests
```

**Design notes:** charts use one blue hue for single series, a blue/red diverging pair for
SHAP effects (raises / lowers the price), and a light-to-dark blue scale for the map. The
asking-price badge always pairs its colour with an icon and a text label, so it doesn't rely
on colour alone. Dark mode switches automatically with your system theme.
