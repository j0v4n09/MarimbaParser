export type Mode = "marimba" | "drumline" | "auto"

export type Hit = {
  beat?: number | string | null
  slot?: number | string | null
  instrument?: string | null
  note?: string | null
  articulation?: string | null
  div_type?: string | null
  note_value?: string | null
  is_tuplet?: boolean
  error_ms?: number | null
  snapped?: number | null
  raw_start?: number | null
  start?: number | null
}

export type AnalyzeResult = {
  filename?: string
  mode: Mode
  tempo: number
  duration: number
  instruments?: Record<string, number>
  events?: Hit[]
  quantized?: Hit[]
  pitch_count?: number
  hit_count?: number
  score?: {
    musicxml?: string
    midi?: string
    svg_pages?: string[]
  }
}
