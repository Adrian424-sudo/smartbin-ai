import { useState, useEffect } from 'react'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, Legend
} from 'recharts'
import { getMetrics } from '../api/client'
import { Spinner, SectionCard } from '../components/UI'

// ── Colors ────────────────────────────────────────────────────────────────────
const CAT_COLORS = {
  organico:      '#2d6a4f',
  reciclable:    '#e76f00',
  no_reciclable: '#6c757d',
}
const CAT_LABELS = {
  organico:      'Orgánico',
  reciclable:    'Reciclable',
  no_reciclable: 'No Reciclable',
}
const METRIC_COLORS = {
  precision: '#4a90d9',
  recall:    '#f4a261',
  f1:        '#2d6a4f',
}

// ── Big metric card ───────────────────────────────────────────────────────────
function BigMetric({ label, value, icon, color, threshold = 0.85 }) {
  const pct     = typeof value === 'number' ? value : 0
  const above   = pct >= threshold
  const display = `${(pct * 100).toFixed(1)}%`

  return (
    <div className="bg-[#0e1420] border border-[#1e2d45] rounded-2xl p-5 space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-lg">{icon}</span>
        <div className={`text-xs font-mono px-2 py-0.5 rounded-full border
          ${above
            ? 'border-[#2d6a4f] text-[#52b788] bg-[#1b4332]/30'
            : 'border-[#6c757d]  text-[#868e96] bg-[#2d2d2d]/30'}`}>
          {above ? '✅ ≥85%' : '⚠️ <85%'}
        </div>
      </div>
      <div>
        <div className="font-display font-bold text-3xl text-white">{display}</div>
        <div className="text-xs text-[#5a7290] font-mono mt-0.5">{label}</div>
      </div>
      <div className="h-1.5 bg-[#1e2d45] rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700"
          style={{ width: display, background: above ? color : '#6c757d' }}
        />
      </div>
    </div>
  )
}

// ── Custom tooltip ────────────────────────────────────────────────────────────
const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-[#141c2e] border border-[#1e2d45] rounded-xl p-3 text-xs font-mono shadow-xl">
      <div className="text-[#c9d8f0] font-bold mb-2">{label}</div>
      {payload.map(p => (
        <div key={p.dataKey} className="flex justify-between gap-6" style={{ color: p.fill }}>
          <span>{p.name}</span>
          <span className="font-bold">{(p.value * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  )
}

// ── Confusion matrix mini ─────────────────────────────────────────────────────
function MiniConfusionMatrix({ data }) {
  if (!data) return null
  const classes = ['organico', 'reciclable', 'no_reciclable']
  const labels  = ['Org.', 'Rec.', 'No Rec.']

  // Build 3x3 matrix from per_class metrics (approximate)
  const matrix = classes.map((c, i) =>
    classes.map((_, j) => (i === j ? data[c]?.support ?? 0 : 0))
  )

  const maxVal = Math.max(...matrix.flat())

  return (
    <div className="space-y-2">
      {/* Column headers */}
      <div className="grid grid-cols-4 gap-1 text-center">
        <div className="text-[10px] text-[#5a7290] font-mono" />
        {labels.map(l => (
          <div key={l} className="text-[10px] text-[#5a7290] font-mono truncate">{l}</div>
        ))}
      </div>
      {/* Rows */}
      {matrix.map((row, i) => (
        <div key={i} className="grid grid-cols-4 gap-1 items-center">
          <div className="text-[10px] text-[#5a7290] font-mono truncate text-right pr-1">
            {labels[i]}
          </div>
          {row.map((val, j) => {
            const intensity = maxVal > 0 ? val / maxVal : 0
            const isdiag    = i === j
            return (
              <div
                key={j}
                className="aspect-square rounded-lg flex items-center justify-center text-[10px]
                           font-mono font-bold"
                style={{
                  background: isdiag
                    ? `rgba(0,212,255,${0.08 + intensity * 0.4})`
                    : `rgba(255,71,87,${intensity * 0.3})`,
                  color: isdiag ? '#00d4ff' : intensity > 0.3 ? '#ff7675' : '#5a7290',
                  border: `1px solid ${isdiag ? '#1e2d45' : '#1e2d45'}`,
                }}
              >
                {val}
              </div>
            )
          })}
        </div>
      ))}
      <div className="text-[9px] text-[#3a5070] font-mono text-center mt-1">
        Diagonal = correctas · Fuera = errores
      </div>
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────
export default function MetricsDash() {
  const [metrics, setMetrics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState(null)

  useEffect(() => {
    getMetrics()
      .then(setMetrics)
      .catch(e => setError(e.response?.data?.detail ?? 'No se encontraron métricas.'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return (
    <div className="flex justify-center py-24">
      <Spinner size="lg" label="Cargando métricas del modelo..." />
    </div>
  )

  if (error) return (
    <div className="fade-up max-w-xl mx-auto mt-16 text-center space-y-4">
      <div className="text-5xl opacity-30">📊</div>
      <div className="text-[#c9d8f0] font-display font-semibold">Sin métricas disponibles</div>
      <div className="text-[#5a7290] text-sm">{error}</div>
      <div className="text-xs font-mono text-[#3a5070] bg-[#0e1420] border border-[#1e2d45]
                      rounded-xl p-4 text-left">
        <div className="text-[#00d4ff] mb-2">Para generar métricas, ejecuta:</div>
        <div>python training/train_classifier.py</div>
        <div>python training/evaluate.py</div>
      </div>
    </div>
  )

  const g  = metrics?.global ?? {}
  const pc = metrics?.per_class ?? {}

  // Chart data
  const barData = Object.entries(pc).map(([cls, m]) => ({
    name:      CAT_LABELS[cls] ?? cls,
    precision: m.precision ?? 0,
    recall:    m.recall    ?? 0,
    f1:        m.f1        ?? 0,
    fill:      CAT_COLORS[cls] ?? '#4a90d9',
  }))

  const radarData = [
    { metric: 'Accuracy',  value: g.accuracy  ?? 0 },
    { metric: 'Precision', value: g.precision  ?? 0 },
    { metric: 'Recall',    value: g.recall     ?? 0 },
    { metric: 'F1-Score',  value: g.f1         ?? 0 },
    { metric: 'Conf ≥85%', value: (g.pct_high_confidence ?? 0) / 100 },
  ]

  return (
    <div className="fade-up space-y-5">

      {/* ── Header info ───────────────────────────────────────────────────── */}
      {metrics?.timestamp && (
        <div className="flex flex-wrap items-center gap-3 text-xs font-mono text-[#5a7290]">
          <span>🕐 Evaluado: {new Date(metrics.timestamp).toLocaleString('es-MX')}</span>
          {metrics.class_names && (
            <span>📦 Clases: {metrics.class_names.join(' · ')}</span>
          )}
          {g.n_samples && <span>🖼️ Muestras test: {g.n_samples}</span>}
        </div>
      )}

      {/* ── Big 4 metrics ─────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <BigMetric label="Accuracy"         value={g.accuracy}  icon="🎯" color="#00d4ff" />
        <BigMetric label="Precision (macro)"value={g.precision} icon="🔍" color="#4a90d9" />
        <BigMetric label="Recall (macro)"   value={g.recall}    icon="📡" color="#f4a261" />
        <BigMetric label="F1-Score (macro)" value={g.f1}        icon="⚖️" color="#2d6a4f" />
      </div>

      {/* ── Charts row ────────────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

        {/* Bar chart: per-class metrics */}
        <SectionCard title="Métricas por Clase" icon="📊">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={barData} margin={{ top: 8, right: 8, bottom: 0, left: -10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2d45" />
              <XAxis dataKey="name" tick={{ fill: '#5a7290', fontSize: 11 }} />
              <YAxis domain={[0, 1]} tickFormatter={v => `${(v*100).toFixed(0)}%`}
                     tick={{ fill: '#5a7290', fontSize: 10 }} />
              <Tooltip content={<CustomTooltip />} />
              <Legend formatter={(v) => <span style={{ color: '#c9d8f0', fontSize: 11 }}>{v}</span>} />
              <Bar dataKey="precision" name="Precision" fill={METRIC_COLORS.precision} radius={[4,4,0,0]} />
              <Bar dataKey="recall"    name="Recall"    fill={METRIC_COLORS.recall}    radius={[4,4,0,0]} />
              <Bar dataKey="f1"        name="F1-Score"  fill={METRIC_COLORS.f1}        radius={[4,4,0,0]} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>

        {/* Radar chart: global profile */}
        <SectionCard title="Perfil Global del Modelo" icon="🕸️">
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#1e2d45" />
              <PolarAngleAxis dataKey="metric"
                tick={{ fill: '#5a7290', fontSize: 11 }} />
              <Radar name="Modelo" dataKey="value"
                stroke="#00d4ff" fill="#00d4ff" fillOpacity={0.15}
                strokeWidth={2} dot={{ fill: '#00d4ff', r: 3 }} />
            </RadarChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>

      {/* ── Per-class detail table ─────────────────────────────────────────── */}
      <SectionCard title="Detalle por Clase" icon="📋">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[#1e2d45]">
                {['Categoría', 'Precision', 'Recall', 'F1-Score', 'Muestras', '≥85%'].map(h => (
                  <th key={h} className="px-4 py-2.5 text-left text-xs font-mono
                                        uppercase tracking-wider text-[#5a7290]">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(pc).map(([cls, m]) => {
                const color = CAT_COLORS[cls] ?? '#4a90d9'
                const above = m.f1 >= 0.85
                return (
                  <tr key={cls} className="border-b border-[#1e2d45]/50 hover:bg-[#141c2e]
                                           transition-colors">
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <div className="w-2.5 h-2.5 rounded-full" style={{ background: color }} />
                        <span className="font-medium text-[#c9d8f0]">
                          {CAT_LABELS[cls] ?? cls}
                        </span>
                      </div>
                    </td>
                    {[m.precision, m.recall, m.f1].map((val, i) => (
                      <td key={i} className="px-4 py-3 font-mono">
                        <span
                          className="px-2 py-0.5 rounded-lg text-xs"
                          style={{
                            background: val >= 0.85 ? color + '22' : '#2d2d2d',
                            color:      val >= 0.85 ? color        : '#868e96',
                          }}
                        >
                          {(val * 100).toFixed(1)}%
                        </span>
                      </td>
                    ))}
                    <td className="px-4 py-3 font-mono text-[#5a7290] text-xs">
                      {m.support ?? '—'}
                    </td>
                    <td className="px-4 py-3 text-center">
                      {above ? '✅' : '⚠️'}
                    </td>
                  </tr>
                )
              })}

              {/* Global row */}
              <tr className="bg-[#141c2e]">
                <td className="px-4 py-3 font-display font-semibold text-[#c9d8f0]">
                  Global (macro)
                </td>
                {[g.precision, g.recall, g.f1].map((val, i) => (
                  <td key={i} className="px-4 py-3 font-mono">
                    <span className={`px-2 py-0.5 rounded-lg text-xs font-bold
                      ${(val ?? 0) >= 0.85
                        ? 'bg-[#1b4332]/40 text-[#52b788]'
                        : 'bg-[#2d2d2d]    text-[#868e96]'}`}>
                      {((val ?? 0) * 100).toFixed(1)}%
                    </span>
                  </td>
                ))}
                <td className="px-4 py-3 font-mono text-[#5a7290] text-xs">
                  {g.n_samples ?? '—'}
                </td>
                <td className="px-4 py-3 text-center font-bold">
                  {(g.f1 ?? 0) >= 0.85 ? '🎯' : '⚠️'}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </SectionCard>

      {/* ── Confidence + Confusion ─────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

        <SectionCard title="Cobertura del Umbral ≥85%" icon="🎚️">
          <div className="space-y-4">
            <div className="text-center py-4">
              <div className="font-display font-bold text-4xl text-[#00d4ff]">
                {g.pct_high_confidence?.toFixed(1) ?? '—'}%
              </div>
              <div className="text-xs text-[#5a7290] font-mono mt-1">
                de predicciones superan el umbral
              </div>
            </div>
            <div className="h-3 bg-[#1e2d45] rounded-full overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-[#00d4ff] to-[#00ff9d]
                           transition-all duration-1000"
                style={{ width: `${g.pct_high_confidence ?? 0}%` }}
              />
            </div>
            <div className="flex justify-between text-xs font-mono text-[#3a5070]">
              <span>0% — sin confianza</span>
              <span style={{ color: '#ffd166' }}>85% — umbral</span>
              <span>100%</span>
            </div>
            {g.n_high_confidence != null && (
              <div className="text-center text-xs text-[#5a7290] font-mono">
                {g.n_high_confidence} / {g.n_samples} muestras
              </div>
            )}
          </div>
        </SectionCard>

        <SectionCard title="Matriz de Confusión (estimada)" icon="🔢">
          <MiniConfusionMatrix data={pc} />
        </SectionCard>
      </div>

      {/* ── Model info ────────────────────────────────────────────────────── */}
      {metrics?.model && (
        <SectionCard title="Información del Modelo" icon="🧠">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
            {[
              ['Arquitectura', metrics.model ?? 'EfficientNet-B4'],
              ['Dispositivo',  metrics.device ?? 'cpu'],
              ['Mejor epoch',  metrics.best_epoch ?? '—'],
              ['Tiempo entren.', metrics.elapsed_minutes
                ? `${metrics.elapsed_minutes} min` : '—'],
            ].map(([k, v]) => (
              <div key={k} className="p-3 rounded-xl bg-[#060a10] border border-[#1e2d45] space-y-1">
                <div className="text-[#3a5070]">{k}</div>
                <div className="text-[#00d4ff] font-semibold truncate">{v}</div>
              </div>
            ))}
          </div>
        </SectionCard>
      )}

    </div>
  )
}
