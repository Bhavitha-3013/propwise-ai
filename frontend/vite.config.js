// Vite = the development server + build tool for the React app.
// The "proxy" forwards /api and /health calls to the FastAPI backend on port 8000,
// so the browser only ever talks to http://localhost:5173 during development.
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const API = process.env.PROPWISE_API ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1200 },
  server: {
    port: 5173,
    proxy: { '/api': API, '/health': API },
  },
  preview: {
    port: 4173,
    proxy: { '/api': API, '/health': API },
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/tests/setup.js',
  },
})
