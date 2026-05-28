import { useState, useEffect, useRef, useCallback } from 'react'
import { createStream, captureWebcam } from '../api/client'
import {
  BinCard, ProbabilityBars, Spinner, SectionCard, InferenceTime
} from '../components/UI'

// ── Status pill ───────────────────────────────────────────────────────────────
const Pill = ({ active }) => (
  <div className={`flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono border
    ${active
      ? 'bg-[#1b4332]/40 border-[#2d6a4f] text-[#52b788]'
      : 'bg-[#2d1b00]/40 border-[#6c757d]  text-[#868e96]'}`}>
    <div className={`w-1.5 h-1.5 rounded-full ${active ? 'bg-[#52b788] animate-pulse' : 'bg-[#6c757d]'}`} />
    {active ? 'Transmitiendo' : 'Detenido'}
  </div>
)

// ── Scanline overlay ──────────────────────────────────────────────────────────
const ScanOverlay = ({ active }) =>
  active ? <div className="scan-line" /> : null

export default function LiveCamera() {
  const [streaming,    setStreaming]    = useState(false)
  const [result,       setResult]       = useState(null)
  const [imgSrc,       setImgSrc]       = useState(null)
  const [error,        setError]        = useState(null)
  const [capturing,    setCapturing]    = useState(false)
  const [frameCount,   setFrameCount]   = useState(0)
  const [fps,          setFps]          = useState(0)

  const streamRef  = useRef(null)
  const fpsRef     = useRef({ count: 0, last: Date.now() })

  // ── Handlers ────────────────────────────────────────────────────────────────
  const onFrame = useCallback((msg) => {
    if (msg.type === 'frame' || msg.type === 'capture') {
      if (msg.base64) {
        setImgSrc(`data:image/jpeg;base64,${msg.base64}`)
      }
      if (msg.result) {
        setResult(msg.result)
      }

      // FPS counter
      fpsRef.current.count++
      const now  = Date.now()
      const diff = (now - fpsRef.current.last) / 1000
      if (diff >= 1) {
        setFps(Math.round(fpsRef.current.count / diff))
        fpsRef.current = { count: 0, last: now }
      }
      setFrameCount(c => c + 1)
    } else if (msg.type === 'error') {
      setError(msg.message)
    }
  }, [])

  const startStream = useCallback(() => {
    setError(null)
    setResult(null)
    streamRef.current = createStream(onFrame, (e) => {
      setError('Error de conexión con la API. ¿Está corriendo el backend?')
      setStreaming(false)
    })
    setStreaming(true)
  }, [onFrame])

  const stopStream = useCallback(() => {
    streamRef.current?.stop()
    streamRef.current = null
    setStreaming(false)
  }, [])

  const capture = useCallback(async () => {
    setCapturing(true)
    try {
      if (streamRef.current) {
        streamRef.current.capture()
      } else {
        // Fallback: REST endpoint
        const res = await captureWebcam()
        if (res.annotated_base64) setImgSrc(`data:image/jpeg;base64,${res.annotated_base64}`)
        setResult(res)
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setTimeout(() => setCapturing(false), 600)
    }
  }, [])

  // Cleanup on unmount
  useEffect(() => () => streamRef.current?.stop(), [])

  // ── Layout ───────────────────────────────────────────────────────────────────
  return (
    <div className="fade-up grid grid-cols-1 lg:grid-cols-3 gap-5">

      {/* ── Camera feed ───────────────────────────────────────────────────── */}
      <div className="lg:col-span-2 space-y-4">

        <SectionCard
          title="Cámara en Tiempo Real"
          icon="📷"
        >
          {/* Video frame */}
          <div className="relative bg-[#060a10] rounded-xl overflow-hidden aspect-video
                          border border-[#1e2d45] flex items-center justify-center">

            {imgSrc ? (
              <>
                <img
                  src={imgSrc}
                  alt="Stream"
                  className="w-full h-full object-contain"
                />
                <ScanOverlay active={streaming} />

                {/* FPS badge */}
                {streaming && (
                  <div className="absolute top-3 right-3 bg-[#060a10]/80 border border-[#1e2d45]
                                  rounded-lg px-2.5 py-1 text-xs font-mono text-[#00d4ff]">
                    {fps} FPS · {frameCount} frames
                  </div>
                )}

                {/* Result overlay badge */}
                {result && (
                  <div
                    className="absolute bottom-3 left-3 right-3 flex items-center gap-3
                               bg-[#060a10]/90 rounded-xl px-4 py-2.5 border"
                    style={{ borderColor: (result.bin_color ?? '#1e2d45') + '66' }}
                  >
                    <span className="text-2xl">{result.bin_emoji ?? '🗑️'}</span>
                    <div className="flex-1 min-w-0">
                      <div className="text-white font-display font-bold text-sm truncate">
                        {result.final_label ?? result.class_label}
                      </div>
                      <div className="text-[#5a7290] text-xs font-mono truncate">
                        {Math.round((result.final_confidence ?? result.confidence ?? 0) * 100)}% confianza
                      </div>
                    </div>
                    <div
                      className="text-xs font-mono font-bold px-2 py-1 rounded-lg"
                      style={{
                        background: (result.bin_color ?? '#00d4ff') + '22',
                        color:      result.bin_color ?? '#00d4ff',
                      }}
                    >
                      {result.above_threshold ? '✅ ≥85%' : '⚠️ <85%'}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="flex flex-col items-center gap-4 text-[#5a7290]">
                <div className="text-6xl opacity-30 animate-float">📷</div>
                <p className="text-sm font-mono">
                  {streaming ? 'Esperando frames...' : 'Inicia el stream para ver la cámara'}
                </p>
              </div>
            )}
          </div>

          {/* Controls */}
          <div className="flex items-center gap-3 mt-4 flex-wrap">
            {!streaming ? (
              <button
                onClick={startStream}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-display
                           font-semibold bg-gradient-to-r from-[#00d4ff] to-[#00ff9d]
                           text-[#080b10] hover:opacity-90 transition-opacity"
              >
                ▶ Iniciar Stream
              </button>
            ) : (
              <button
                onClick={stopStream}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-display
                           font-semibold bg-[#c0392b]/20 border border-[#c0392b]/40
                           text-[#ff7675] hover:bg-[#c0392b]/30 transition-colors"
              >
                ⏹ Detener
              </button>
            )}

            <button
              onClick={capture}
              disabled={capturing}
              className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-display
                         font-semibold bg-[#141c2e] border border-[#1e2d45] text-[#c9d8f0]
                         hover:border-[#00d4ff] hover:text-[#00d4ff] transition-all
                         disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {capturing ? <Spinner size="sm" label="" /> : '📸'}
              Capturar y Analizar
            </button>

            <Pill active={streaming} />
          </div>

          {/* Error */}
          {error && (
            <div className="mt-3 p-3 rounded-xl bg-[#c0392b]/10 border border-[#c0392b]/30
                            text-[#ff7675] text-xs font-mono">
              ⚠️ {error}
            </div>
          )}
        </SectionCard>
      </div>

      {/* ── Results panel ─────────────────────────────────────────────────── */}
      <div className="space-y-4">

        {/* Bin recommendation */}
        <SectionCard title="Resultado" icon="🎯">
          {result ? (
            <div className="space-y-4">
              <BinCard result={result} />
              <InferenceTime ms={result.inference_ms} />
            </div>
          ) : (
            <div className="py-8 text-center space-y-2">
              <div className="text-3xl opacity-20">🎯</div>
              <p className="text-[#5a7290] text-xs font-mono">
                Captura un frame para ver el resultado
              </p>
            </div>
          )}
        </SectionCard>

        {/* Probabilities */}
        {result?.classification?.probabilities && (
          <SectionCard title="Probabilidades" icon="📊">
            <ProbabilityBars probabilities={result.classification.probabilities} />
          </SectionCard>
        )}
        {result?.probabilities && !result?.classification && (
          <SectionCard title="Probabilidades" icon="📊">
            <ProbabilityBars probabilities={result.probabilities} />
          </SectionCard>
        )}

        {/* Instructions */}
        {!result && (
          <SectionCard title="Instrucciones" icon="ℹ️">
            <ol className="space-y-3 text-sm text-[#5a7290]">
              {[
                'Conecta tu webcam al PC',
                'Presiona "Iniciar Stream"',
                'Coloca el residuo frente a la cámara',
                'Presiona "Capturar y Analizar"',
                'El sistema identificará el tipo de basura y el contenedor correcto',
              ].map((step, i) => (
                <li key={i} className="flex gap-3">
                  <span className="w-5 h-5 rounded-full bg-[#141c2e] border border-[#1e2d45]
                                   flex items-center justify-center text-[10px] font-mono
                                   text-[#00d4ff] flex-shrink-0 mt-0.5">
                    {i + 1}
                  </span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </SectionCard>
        )}
      </div>
    </div>
  )
}
