// ── BinCard ───────────────────────────────────────────────────────────────────
// Muestra el contenedor recomendado con color, emoji y consejo
export function BinCard({ result, compact = false }) {
  if (!result) return null

  const conf    = result.final_confidence ?? result.confidence ?? 0
  const label   = result.final_label      ?? result.class_label ?? '—'
  const rec     = result.recommendation   ?? ''
  const color   = result.bin_color        ?? '#4a90d9'
  const emoji   = result.bin_emoji        ?? '🗑️'
  const binName = result.bin_name         ?? ''
  const icon    = result.icon             ?? '🗑️'
  const above   = result.above_threshold  ?? conf >= 0.85

  if (compact) return (
    <div className="flex items-center gap-3 p-3 rounded-xl border"
         style={{ borderColor: color + '55', background: color + '11' }}>
      <span className="text-2xl">{emoji}</span>
      <div className="flex-1 min-w-0">
        <div className="font-display font-bold text-sm text-white truncate">{label}</div>
        <div className="text-xs text-[#5a7290] truncate">{binName}</div>
      </div>
      <ConfidenceBadge conf={conf} above={above} />
    </div>
  )

  return (
    <div className="rounded-2xl border p-5 space-y-4"
         style={{ borderColor: color + '55', background: color + '0d' }}>

      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-16 h-16 rounded-2xl flex items-center justify-center text-3xl shadow-lg"
             style={{ background: color + '22', border: `2px solid ${color}55` }}>
          {emoji}
        </div>
        <div>
          <div className="text-xs font-mono uppercase tracking-widest mb-1"
               style={{ color: color }}>
            Categoría detectada
          </div>
          <div className="font-display font-bold text-2xl text-white">{label}</div>
          <div className="text-sm text-[#5a7290]">{binName}</div>
        </div>
      </div>

      {/* Confidence */}
      <ConfidenceBar conf={conf} color={color} above={above} />

      {/* Recommendation */}
      <div className="flex gap-3 p-3 rounded-xl bg-[#0e1420] border border-[#1e2d45]">
        <span className="text-xl flex-shrink-0">{icon}</span>
        <p className="text-sm text-[#c9d8f0] leading-relaxed">{rec}</p>
      </div>
    </div>
  )
}

// ── ConfidenceBar ─────────────────────────────────────────────────────────────
export function ConfidenceBar({ conf, color = '#00d4ff', above = true }) {
  const pct    = Math.round((conf ?? 0) * 100)
  const width  = `${pct}%`
  const barColor = above ? color : '#6c757d'

  return (
    <div className="space-y-1.5">
      <div className="flex justify-between items-center text-xs">
        <span className="text-[#5a7290] font-mono">Confianza del modelo</span>
        <span className="font-mono font-bold" style={{ color: above ? color : '#6c757d' }}>
          {pct}%
          {!above && <span className="ml-2 text-[#6c757d]">(bajo umbral)</span>}
        </span>
      </div>
      <div className="h-2.5 bg-[#1e2d45] rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700 ease-out"
          style={{ width, background: `linear-gradient(90deg, ${barColor}99, ${barColor})` }}
        />
      </div>
      <div className="flex justify-between text-[10px] text-[#3a5070] font-mono">
        <span>0%</span>
        <span style={{ color: '#ffd166' }}>Umbral: 85%</span>
        <span>100%</span>
      </div>
    </div>
  )
}

// ── ConfidenceBadge ───────────────────────────────────────────────────────────
export function ConfidenceBadge({ conf, above }) {
  const pct = Math.round((conf ?? 0) * 100)
  return (
    <div className={`px-2.5 py-1 rounded-lg text-xs font-mono font-bold border
      ${above
        ? 'bg-[#1b4332]/40 border-[#2d6a4f] text-[#52b788]'
        : 'bg-[#2d1b00]/40 border-[#6c757d] text-[#868e96]'}`}>
      {pct}%
    </div>
  )
}

// ── ProbabilityBars ───────────────────────────────────────────────────────────
const CAT_COLORS = {
  organico:      '#2d6a4f',
  reciclable:    '#e76f00',
  no_reciclable: '#495057',
}
const CAT_LABELS = {
  organico:      'Orgánico',
  reciclable:    'Reciclable',
  no_reciclable: 'No Reciclable',
}
const CAT_EMOJI = {
  organico: '🟢', reciclable: '🟡', no_reciclable: '⚫',
}

export function ProbabilityBars({ probabilities }) {
  if (!probabilities) return null

  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1])

  return (
    <div className="space-y-2.5">
      <div className="text-xs font-mono text-[#5a7290] uppercase tracking-widest mb-3">
        Distribución de probabilidades
      </div>
      {entries.map(([cls, prob]) => {
        const pct   = Math.round(prob * 100)
        const color = CAT_COLORS[cls] ?? '#4a90d9'
        return (
          <div key={cls} className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <div className="flex items-center gap-2">
                <span>{CAT_EMOJI[cls] ?? '🗑️'}</span>
                <span className="text-[#c9d8f0] font-medium">{CAT_LABELS[cls] ?? cls}</span>
              </div>
              <span className="font-mono font-bold" style={{ color }}>{pct}%</span>
            </div>
            <div className="h-1.5 bg-[#1e2d45] rounded-full overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-700"
                style={{ width: `${pct}%`, background: color }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ── BBoxOverlay ───────────────────────────────────────────────────────────────
// Canvas overlay que dibuja el bounding box sobre la imagen
export function BBoxOverlay({ imgSrc, bbox, color = '#00d4ff', label = '' }) {
  if (!imgSrc) return null

  return (
    <div className="relative inline-block w-full">
      <img src={imgSrc} alt="Resultado" className="w-full rounded-xl object-cover" />
      {bbox && (
        <svg
          className="absolute inset-0 w-full h-full"
          viewBox={`0 0 ${bbox.img_w ?? 640} ${bbox.img_h ?? 480}`}
          preserveAspectRatio="none"
        >
          <rect
            x={bbox.x1} y={bbox.y1}
            width={bbox.x2 - bbox.x1} height={bbox.y2 - bbox.y1}
            fill="none" stroke={color} strokeWidth="3"
            strokeDasharray="8 4" rx="4"
          />
          <rect x={bbox.x1} y={bbox.y1 - 24}
                width={label.length * 8 + 12} height={22}
                fill={color} rx="3" />
          <text x={bbox.x1 + 6} y={bbox.y1 - 8}
                fill="white" fontSize="13" fontFamily="JetBrains Mono, monospace"
                fontWeight="600">
            {label}
          </text>
        </svg>
      )}
    </div>
  )
}

// ── Spinner ───────────────────────────────────────────────────────────────────
export function Spinner({ size = 'md', label = 'Procesando...' }) {
  const sz = { sm: 'w-5 h-5', md: 'w-8 h-8', lg: 'w-12 h-12' }[size]
  return (
    <div className="flex flex-col items-center gap-3">
      <div className={`${sz} border-2 border-[#1e2d45] border-t-[#00d4ff] rounded-full animate-spin`} />
      {label && <p className="text-xs text-[#5a7290] font-mono">{label}</p>}
    </div>
  )
}

// ── EmptyState ────────────────────────────────────────────────────────────────
export function EmptyState({ icon = '🗑️', title, subtitle }) {
  return (
    <div className="flex flex-col items-center justify-center py-16 text-center space-y-3">
      <div className="text-5xl opacity-30">{icon}</div>
      <div className="text-[#c9d8f0] font-display font-semibold text-lg">{title}</div>
      {subtitle && <div className="text-[#5a7290] text-sm max-w-xs">{subtitle}</div>}
    </div>
  )
}

// ── SectionCard ───────────────────────────────────────────────────────────────
export function SectionCard({ title, icon, children, className = '' }) {
  return (
    <div className={`bg-[#0e1420] border border-[#1e2d45] rounded-2xl overflow-hidden ${className}`}>
      {(title || icon) && (
        <div className="flex items-center gap-2 px-5 py-3.5 border-b border-[#1e2d45] bg-[#141c2e]/60">
          {icon && <span className="text-base">{icon}</span>}
          {title && (
            <span className="font-display font-semibold text-sm text-[#c9d8f0]">{title}</span>
          )}
        </div>
      )}
      <div className="p-5">{children}</div>
    </div>
  )
}

// ── InferenceTime ─────────────────────────────────────────────────────────────
export function InferenceTime({ ms }) {
  if (!ms) return null
  return (
    <div className="flex items-center gap-1.5 text-[10px] font-mono text-[#3a5070]">
      <span>⚡</span>
      <span>Inferencia: {ms} ms</span>
    </div>
  )
}
