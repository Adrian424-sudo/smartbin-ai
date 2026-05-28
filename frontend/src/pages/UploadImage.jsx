import { useState, useRef, useCallback } from 'react'
import { pipelineImage } from '../api/client'
import {
  BinCard, ProbabilityBars, Spinner, SectionCard, InferenceTime
} from '../components/UI'

// ── Drop zone ─────────────────────────────────────────────────────────────────
function DropZone({ onFile, dragging, setDragging }) {
  const inputRef = useRef()

  const handleDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file && file.type.startsWith('image/')) onFile(file)
  }

  return (
    <div
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className={`relative border-2 border-dashed rounded-2xl p-10 text-center cursor-pointer
                  transition-all duration-300 flex flex-col items-center gap-4
        ${dragging
          ? 'border-[#00d4ff] bg-[#00d4ff]/05 scale-[1.01]'
          : 'border-[#1e2d45] hover:border-[#00d4ff]/50 hover:bg-[#141c2e]/50'}`}
    >
      <div className={`text-5xl transition-transform duration-300 ${dragging ? 'scale-125' : 'animate-float'}`}>
        🖼️
      </div>
      <div>
        <p className="font-display font-semibold text-[#c9d8f0] mb-1">
          {dragging ? 'Suelta la imagen aquí' : 'Arrastra una imagen o haz clic'}
        </p>
        <p className="text-xs text-[#5a7290] font-mono">
          JPG, JPEG, PNG, WEBP, BMP · Máx 10 MB
        </p>
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={e => e.target.files[0] && onFile(e.target.files[0])}
      />

      {dragging && (
        <div className="absolute inset-0 rounded-2xl border-2 border-[#00d4ff]
                        bg-[#00d4ff]/05 pointer-events-none" />
      )}
    </div>
  )
}

// ── Annotated image with bbox ─────────────────────────────────────────────────
function AnnotatedImage({ base64, result, original }) {
  const [showOriginal, setShowOriginal] = useState(false)
  const src = showOriginal
    ? (original ? URL.createObjectURL(original) : null)
    : (base64   ? `data:image/jpeg;base64,${base64}` : null)

  if (!src) return null

  return (
    <div className="space-y-3">
      <div className="relative rounded-xl overflow-hidden border border-[#1e2d45] bg-[#060a10]">
        <img src={src} alt="Resultado" className="w-full object-contain max-h-80" />

        {/* Toggle */}
        <button
          onClick={() => setShowOriginal(v => !v)}
          className="absolute top-3 right-3 text-xs font-mono px-3 py-1.5 rounded-lg
                     bg-[#060a10]/80 border border-[#1e2d45] text-[#5a7290]
                     hover:text-[#00d4ff] hover:border-[#00d4ff]/50 transition-colors"
        >
          {showOriginal ? '🔍 Ver anotada' : '🖼️ Ver original'}
        </button>
      </div>

      {/* Image info */}
      {result?.image_size && (
        <div className="flex gap-4 text-[10px] font-mono text-[#3a5070]">
          <span>📐 {result.image_size.width} × {result.image_size.height} px</span>
          <InferenceTime ms={result.inference_ms} />
        </div>
      )}
    </div>
  )
}

// ── Detection info ────────────────────────────────────────────────────────────
function DetectionInfo({ det }) {
  if (!det?.bbox) return null
  const { x1, y1, x2, y2, width, height } = det.bbox
  return (
    <div className="grid grid-cols-2 gap-2 text-xs font-mono">
      {[
        ['X1, Y1', `${x1}, ${y1}`],
        ['X2, Y2', `${x2}, ${y2}`],
        ['Ancho',  `${width} px`],
        ['Alto',   `${height} px`],
      ].map(([k, v]) => (
        <div key={k} className="flex justify-between items-center p-2 rounded-lg bg-[#060a10]
                                border border-[#1e2d45]">
          <span className="text-[#5a7290]">{k}</span>
          <span className="text-[#00d4ff]">{v}</span>
        </div>
      ))}
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────
export default function UploadImage() {
  const [file,     setFile]     = useState(null)
  const [preview,  setPreview]  = useState(null)
  const [result,   setResult]   = useState(null)
  const [loading,  setLoading]  = useState(false)
  const [error,    setError]    = useState(null)
  const [dragging, setDragging] = useState(false)

  const handleFile = useCallback((f) => {
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
  }, [])

  const analyze = useCallback(async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await pipelineImage(file)
      setResult(res)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message ?? 'Error al analizar la imagen')
    } finally {
      setLoading(false)
    }
  }, [file])

  const reset = () => {
    setFile(null); setPreview(null); setResult(null); setError(null)
  }

  return (
    <div className="fade-up grid grid-cols-1 lg:grid-cols-3 gap-5">

      {/* ── Left: Upload + Image ─────────────────────────────────────────── */}
      <div className="lg:col-span-2 space-y-4">

        <SectionCard title="Subir Imagen" icon="🖼️">

          {/* Drop zone or preview */}
          {!preview ? (
            <DropZone onFile={handleFile} dragging={dragging} setDragging={setDragging} />
          ) : (
            <div className="space-y-4">
              {/* Preview / Annotated result */}
              {result?.annotated_base64 ? (
                <AnnotatedImage
                  base64={result.annotated_base64}
                  result={result}
                  original={file}
                />
              ) : (
                <div className="relative rounded-xl overflow-hidden border border-[#1e2d45] bg-[#060a10]">
                  <img src={preview} alt="Preview" className="w-full object-contain max-h-80" />
                  {loading && (
                    <div className="absolute inset-0 bg-[#060a10]/70 flex items-center justify-center">
                      <div className="space-y-3 text-center">
                        <Spinner size="lg" label="" />
                        <div className="scan-line" />
                        <p className="text-xs font-mono text-[#00d4ff]">Analizando imagen...</p>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* File info */}
              <div className="flex items-center justify-between text-xs font-mono text-[#5a7290]
                              p-3 rounded-xl bg-[#060a10] border border-[#1e2d45]">
                <div className="flex items-center gap-2">
                  <span>📄</span>
                  <span className="truncate max-w-48">{file?.name}</span>
                  <span className="text-[#3a5070]">
                    ({(file?.size / 1024).toFixed(0)} KB)
                  </span>
                </div>
                <button
                  onClick={reset}
                  className="text-[#ff7675] hover:text-[#ff4757] transition-colors"
                >
                  ✕ Limpiar
                </button>
              </div>
            </div>
          )}

          {/* Analyze button */}
          {file && !result && (
            <button
              onClick={analyze}
              disabled={loading}
              className="w-full mt-4 py-3 rounded-xl font-display font-semibold text-sm
                         bg-gradient-to-r from-[#00d4ff] to-[#00ff9d] text-[#080b10]
                         hover:opacity-90 transition-opacity disabled:opacity-50
                         disabled:cursor-not-allowed flex items-center justify-center gap-2"
            >
              {loading ? <Spinner size="sm" label="" /> : '🔍'}
              {loading ? 'Analizando...' : 'Analizar Imagen'}
            </button>
          )}

          {/* Re-analyze */}
          {result && (
            <div className="flex gap-3 mt-4">
              <button
                onClick={analyze}
                disabled={loading}
                className="flex-1 py-2.5 rounded-xl font-display font-semibold text-sm
                           bg-[#141c2e] border border-[#1e2d45] text-[#c9d8f0]
                           hover:border-[#00d4ff] hover:text-[#00d4ff] transition-all"
              >
                🔄 Analizar de nuevo
              </button>
              <button
                onClick={reset}
                className="py-2.5 px-4 rounded-xl font-display font-semibold text-sm
                           bg-[#141c2e] border border-[#1e2d45] text-[#5a7290]
                           hover:border-[#ff7675] hover:text-[#ff7675] transition-all"
              >
                ✕
              </button>
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="mt-3 p-3 rounded-xl bg-[#c0392b]/10 border border-[#c0392b]/30
                            text-[#ff7675] text-xs font-mono">
              ⚠️ {error}
            </div>
          )}
        </SectionCard>

        {/* Detection info */}
        {result?.detection?.bbox && (
          <SectionCard title="Localización (Bounding Box)" icon="📍">
            <DetectionInfo det={result.detection} />
          </SectionCard>
        )}
      </div>

      {/* ── Right: Results ───────────────────────────────────────────────── */}
      <div className="space-y-4">

        <SectionCard title="Resultado del Análisis" icon="🎯">
          {loading ? (
            <div className="py-10 flex justify-center">
              <Spinner size="lg" label="Clasificando residuo..." />
            </div>
          ) : result ? (
            <div className="space-y-4">
              <BinCard result={result} />
              <InferenceTime ms={result.inference_ms} />
            </div>
          ) : (
            <div className="py-10 text-center space-y-3">
              <div className="text-4xl opacity-20">🎯</div>
              <p className="text-[#5a7290] text-sm">
                {file ? 'Presiona "Analizar Imagen"' : 'Sube una imagen para comenzar'}
              </p>
            </div>
          )}
        </SectionCard>

        {/* Probabilities */}
        {result && (
          <SectionCard title="Distribución de Probabilidades" icon="📊">
            <ProbabilityBars
              probabilities={
                result.classification?.probabilities ??
                result.detection?.probabilities ??
                result.probabilities
              }
            />
          </SectionCard>
        )}

        {/* Pipeline steps */}
        {result && (
          <SectionCard title="Pipeline de Inferencia" icon="⚙️">
            <div className="space-y-2">
              {[
                {
                  name:  'Clasificación',
                  model: 'EfficientNet-B4',
                  done:  !!result.classification,
                  conf:  result.classification?.confidence,
                },
                {
                  name:  'Detección',
                  model: 'EfficientDet-D2',
                  done:  !!result.detection?.bbox,
                  conf:  result.detection?.confidence,
                },
                {
                  name:  'Segmentación',
                  model: 'SAM2 Tiny',
                  done:  true,
                  conf:  null,
                },
              ].map(({ name, model, done, conf }) => (
                <div key={name}
                     className="flex items-center justify-between p-2.5 rounded-xl
                                bg-[#060a10] border border-[#1e2d45] text-xs">
                  <div>
                    <div className="font-medium text-[#c9d8f0]">{name}</div>
                    <div className="text-[#3a5070] font-mono">{model}</div>
                  </div>
                  <div className="text-right">
                    <div className={done ? 'text-[#52b788]' : 'text-[#5a7290]'}>
                      {done ? '✅' : '⏳'}
                    </div>
                    {conf != null && (
                      <div className="text-[#00d4ff] font-mono">
                        {Math.round(conf * 100)}%
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </SectionCard>
        )}
      </div>
    </div>
  )
}
