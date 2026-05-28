import { Routes, Route, NavLink, useLocation } from 'react-router-dom'
import { useState, useEffect } from 'react'
import LiveCamera   from './pages/LiveCamera'
import UploadImage  from './pages/UploadImage'
import MetricsDash  from './pages/MetricsDash'
import { getStatus } from './api/client'

// ── Nav link component ────────────────────────────────────────────────────────
const NavItem = ({ to, icon, label }) => (
  <NavLink
    to={to}
    className={({ isActive }) =>
      `flex items-center gap-2.5 px-4 py-2.5 rounded-lg text-sm font-medium transition-all duration-200 font-display
       ${isActive
         ? 'bg-[#141c2e] text-[#00d4ff] border border-[#1e2d45]'
         : 'text-[#5a7290] hover:text-[#c9d8f0] hover:bg-[#0e1420]'}`
    }
  >
    <span className="text-lg">{icon}</span>
    <span>{label}</span>
  </NavLink>
)

// ── Status dot ────────────────────────────────────────────────────────────────
const StatusDot = ({ ok }) => (
  <div className={`flex items-center gap-1.5 text-xs font-mono px-3 py-1.5 rounded-full border
    ${ok
      ? 'border-[#2d6a4f] text-[#52b788] bg-[#1b4332]/30'
      : 'border-[#c0392b] text-[#ff7675] bg-[#c0392b]/10'}`
  }>
    <div className={`w-1.5 h-1.5 rounded-full ${ok ? 'bg-[#52b788] animate-pulse' : 'bg-[#ff7675]'}`} />
    {ok ? 'API online' : 'API offline'}
  </div>
)

// ── App ───────────────────────────────────────────────────────────────────────
export default function App() {
  const [apiOk, setApiOk]   = useState(null)
  const location            = useLocation()

  useEffect(() => {
    const check = () =>
      getStatus()
        .then(() => setApiOk(true))
        .catch(() => setApiOk(false))
    check()
    const id = setInterval(check, 10000)
    return () => clearInterval(id)
  }, [])

  const pageTitle = {
    '/':         'Cámara en Vivo',
    '/upload':   'Analizar Imagen',
    '/metrics':  'Métricas del Modelo',
  }[location.pathname] ?? 'SmartBin AI'

  return (
    <div className="min-h-screen flex flex-col">

      {/* ── Navbar ───────────────────────────────────────────────────────── */}
      <header className="sticky top-0 z-50 glass border-b border-[#1e2d45]">
        <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">

          {/* Logo */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-[#00d4ff] to-[#00ff9d]
                            flex items-center justify-center text-lg shadow-lg">
              🗑️
            </div>
            <div>
              <div className="font-display font-800 text-base text-white leading-none">
                SmartBin <span className="text-[#00d4ff]">AI</span>
              </div>
              <div className="text-[10px] text-[#5a7290] font-mono leading-none mt-0.5">
                Clasificador de Residuos
              </div>
            </div>
          </div>

          {/* Nav */}
          <nav className="hidden md:flex items-center gap-1">
            <NavItem to="/"        icon="📷" label="Cámara en Vivo" />
            <NavItem to="/upload"  icon="🖼️" label="Subir Imagen"   />
            <NavItem to="/metrics" icon="📊" label="Métricas"       />
          </nav>

          {/* Status */}
          {apiOk !== null && <StatusDot ok={apiOk} />}
        </div>

        {/* Mobile nav */}
        <div className="md:hidden flex border-t border-[#1e2d45] px-2 pb-2 pt-1 gap-1">
          <NavItem to="/"        icon="📷" label="Cámara"  />
          <NavItem to="/upload"  icon="🖼️" label="Subir"   />
          <NavItem to="/metrics" icon="📊" label="Métricas"/>
        </div>
      </header>

      {/* ── Page header ──────────────────────────────────────────────────── */}
      <div className="border-b border-[#1e2d45] px-4 py-3 bg-[#0e1420]/60">
        <div className="max-w-7xl mx-auto flex items-center gap-2">
          <span className="text-[#5a7290] text-xs font-mono">smartbin /</span>
          <span className="text-[#00d4ff] text-xs font-mono">{pageTitle}</span>
        </div>
      </div>

      {/* ── Main content ─────────────────────────────────────────────────── */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">
        <Routes>
          <Route path="/"        element={<LiveCamera  />} />
          <Route path="/upload"  element={<UploadImage />} />
          <Route path="/metrics" element={<MetricsDash />} />
        </Routes>
      </main>

      {/* ── Footer ───────────────────────────────────────────────────────── */}
      <footer className="border-t border-[#1e2d45] py-3 text-center">
        <span className="text-[#5a7290] text-xs font-mono">
          SmartBin AI — EfficientNet-B4 + EfficientDet-D2 + SAM2 · Umbral ≥85%
        </span>
      </footer>
    </div>
  )
}
