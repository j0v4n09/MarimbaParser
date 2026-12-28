import { useEffect, useMemo, useRef, useState } from "react"
import { Button } from "@/components/ui/button"
import {
  Dropzone,
  DropzoneContent,
  DropzoneEmptyState,
} from "@/components/ui/dropzone"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { drawTimeline } from "./timeline"
import type { AnalyzeResult, Mode } from "./types"

const HINTS: Record<Mode, string> = {
  marimba: "Writes the pitched notes. Stick clicks with no pitch are left out.",
  drumline: "Skips pitch and labels each hit as snare, bass, or quads.",
  auto: "Keeps pitched marimba notes and labels unpitched hits as snare, bass, or quads.",
}

const ACCEPT = {
  "audio/*": [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"],
}

function summaryLine(data: AnalyzeResult) {
  const parts = [`${Math.round(data.tempo)} BPM`, `${data.hit_count ?? 0} hits`]
  if (data.mode !== "drumline" && data.pitch_count) {
    parts.push(`${data.pitch_count} pitched notes`)
  }
  parts.push(
    data.mode === "drumline"
      ? "drumline"
      : data.mode === "auto"
        ? "marimba and drumline"
        : "marimba",
  )
  return parts.join(", ")
}

function errorMessage(detail: unknown) {
  if (Array.isArray(detail)) {
    return detail
      .map((item) =>
        typeof item === "object" && item && "msg" in item
          ? String((item as { msg: unknown }).msg)
          : JSON.stringify(item),
      )
      .join("; ")
  }
  if (typeof detail === "string" && detail) return detail
  return "The take could not be read. Try a WAV or M4A file."
}

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [mode, setMode] = useState<Mode>("marimba")
  const [tempo, setTempo] = useState("")
  const [threshold, setThreshold] = useState("0.93")
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState("")
  const [statusError, setStatusError] = useState(false)
  const [result, setResult] = useState<AnalyzeResult | null>(null)
  const [tab, setTab] = useState("score")
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const dropRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)

  const files = useMemo(() => (file ? [file] : undefined), [file])

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  useEffect(() => {
    if (!result || tab !== "timing") return
    const canvas = canvasRef.current
    if (!canvas) return
    const redraw = () => drawTimeline(canvas, result)
    const frame = requestAnimationFrame(redraw)
    window.addEventListener("resize", redraw)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener("resize", redraw)
    }
  }, [result, tab])

  function chooseFile(next: File) {
    setFile(next)
    setStatus("")
    setStatusError(false)
    setAudioUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(next)
    })
  }

  async function loadSample() {
    setStatus("Loading the sample take…")
    setStatusError(false)
    try {
      const res = await fetch("/api/sample")
      if (!res.ok) throw new Error("The sample take is not on this machine.")
      const blob = await res.blob()
      chooseFile(new File([blob], "Broccoli.m4a", { type: blob.type || "audio/mp4" }))
      setStatus("")
    } catch (err) {
      setStatusError(true)
      setStatus(err instanceof Error ? err.message : String(err))
    }
  }

  async function transcribe() {
    if (!file) {
      setStatusError(true)
      setStatus("Choose a recording, or use the sample take.")
      return
    }
    setBusy(true)
    setStatusError(false)
    setStatus("Reading the take. The first run loads the pitch model…")
    try {
      const body = new FormData()
      body.append("file", file)
      body.append("mode", mode)
      body.append("tempo", tempo)
      body.append("threshold", threshold)
      const res = await fetch("/api/analyze", { method: "POST", body })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(errorMessage(data.detail))
      const next = data as AnalyzeResult
      setResult(next)
      setTab(next.score?.svg_pages?.length ? "score" : "hits")
      setStatus("")
    } catch (err) {
      setStatusError(true)
      setStatus(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  function startNewRecording() {
    audioRef.current?.pause()
    setResult(null)
    setStatus("")
    setStatusError(false)
    window.scrollTo({ top: 0, behavior: "auto" })
    requestAnimationFrame(() => {
      dropRef.current?.querySelector("button")?.focus()
    })
  }

  const pages = result?.score?.svg_pages || []
  const hits = result?.quantized || []

  return (
    <>
      <a className="skip" href="#main">
        Skip to the take
      </a>
      <main id="main" className="ts-inline">
        <h1 className="title ts-title">MarimbaParser</h1>

        <div className="tools">
          {result ? (
            <>
              {result.score?.musicxml ? (
                <Button variant="outline" asChild>
                  <a href={result.score.musicxml} download>
                    Download MusicXML
                  </a>
                </Button>
              ) : null}
              {result.score?.midi ? (
                <Button variant="outline" asChild>
                  <a href={result.score.midi} download>
                    Download MIDI
                  </a>
                </Button>
              ) : null}
              <Button type="button" onClick={startNewRecording}>
                New recording
              </Button>
            </>
          ) : (
            <Button type="button" variant="outline" onClick={loadSample} disabled={busy}>
              Use the sample take
            </Button>
          )}
        </div>

        <p className="scope text-sm text-muted-foreground">
          {result
            ? `${result.filename || "Transcription"}. ${summaryLine(result)}`
            : "Turn a marimba or drumline recording into a score."}
        </p>

        <div className="work">
          {!result ? (
            <form
              className="grid gap-5"
              onSubmit={(event) => {
                event.preventDefault()
                void transcribe()
              }}
            >
              <div ref={dropRef}>
                <Dropzone
                  accept={ACCEPT}
                  maxFiles={1}
                  src={files}
                  disabled={busy}
                  onDrop={(accepted) => {
                    if (accepted[0]) chooseFile(accepted[0])
                  }}
                  onError={(err) => {
                    setStatusError(true)
                    setStatus(err.message || "That file could not be used.")
                  }}
                  className="min-h-28 bg-card px-6 py-7"
                >
                  <DropzoneEmptyState>
                    <div className="flex flex-col items-center justify-center gap-1">
                      <p className="text-sm font-medium">Drop a recording, or click to choose</p>
                      <p className="text-xs text-muted-foreground">WAV, M4A, MP3, FLAC</p>
                    </div>
                  </DropzoneEmptyState>
                  <DropzoneContent>
                    <div className="flex flex-col items-center justify-center gap-1">
                      <p className="max-w-full truncate text-sm font-medium">{file?.name}</p>
                      <p className="text-xs text-muted-foreground">
                        Drag and drop or click to replace
                      </p>
                    </div>
                  </DropzoneContent>
                </Dropzone>
              </div>

              <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_10rem] md:items-end">
                <div className="grid gap-2">
                  <Label id="mode-label">What is on the recording</Label>
                  <ToggleGroup
                    type="single"
                    value={mode}
                    onValueChange={(value) => {
                      if (value) setMode(value as Mode)
                    }}
                    variant="outline"
                    aria-labelledby="mode-label"
                    className="justify-start"
                  >
                    <ToggleGroupItem
                      value="marimba"
                      className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
                    >
                      Marimba
                    </ToggleGroupItem>
                    <ToggleGroupItem
                      value="drumline"
                      className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
                    >
                      Drumline
                    </ToggleGroupItem>
                    <ToggleGroupItem
                      value="auto"
                      className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
                    >
                      Both
                    </ToggleGroupItem>
                  </ToggleGroup>
                  <p className="text-sm text-muted-foreground">{HINTS[mode]}</p>
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="tempo">Tempo, if you know it</Label>
                  <Input
                    id="tempo"
                    type="number"
                    min={40}
                    max={240}
                    step={1}
                    inputMode="numeric"
                    placeholder="Detect"
                    value={tempo}
                    onChange={(event) => setTempo(event.target.value)}
                    disabled={busy}
                  />
                </div>
              </div>

              {mode !== "drumline" ? (
                <div className="grid gap-2">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    className="w-fit px-2"
                    onClick={() => setShowAdvanced((open) => !open)}
                    aria-expanded={showAdvanced}
                  >
                    {showAdvanced ? "Hide pitch threshold" : "Pitch threshold"}
                  </Button>
                  {showAdvanced ? (
                    <div className="grid max-w-40 gap-2">
                      <Label htmlFor="threshold">Pitch threshold</Label>
                      <Input
                        id="threshold"
                        type="number"
                        min={0.5}
                        max={0.99}
                        step={0.01}
                        inputMode="decimal"
                        value={threshold}
                        onChange={(event) => setThreshold(event.target.value)}
                        disabled={busy}
                      />
                    </div>
                  ) : null}
                </div>
              ) : null}

              <div className="flex flex-wrap items-center gap-3">
                <Button type="submit" disabled={busy}>
                  {busy ? "Transcribing" : "Transcribe"}
                </Button>
              </div>

              {status ? (
                <p
                  className={statusError ? "text-sm text-destructive" : "text-sm text-muted-foreground"}
                  role="status"
                  aria-live="polite"
                >
                  {status}
                </p>
              ) : null}
            </form>
          ) : (
            <section className="grid gap-5">
              {audioUrl ? (
                <audio ref={audioRef} className="w-full" controls src={audioUrl}>
                  Your browser cannot play this recording.
                </audio>
              ) : null}

              {result.instruments && Object.keys(result.instruments).length ? (
                <p className="text-sm text-muted-foreground">
                  {Object.entries(result.instruments)
                    .sort((a, b) => b[1] - a[1])
                    .map(([name, count]) => `${name} ${count}`)
                    .join(", ")}
                </p>
              ) : null}

              <Tabs value={tab} onValueChange={setTab}>
                <TabsList>
                  {pages.length ? <TabsTrigger value="score">Score</TabsTrigger> : null}
                  <TabsTrigger value="hits">Hit list</TabsTrigger>
                  <TabsTrigger value="timing">Hits on the beat</TabsTrigger>
                </TabsList>

                {pages.length ? (
                  <TabsContent value="score" className="grid gap-4">
                    {pages.map((url, index) => (
                      <img
                        key={url}
                        className="score-page"
                        src={url}
                        alt={`Sheet music, page ${index + 1}`}
                        loading="lazy"
                      />
                    ))}
                  </TabsContent>
                ) : null}

                <TabsContent value="hits">
                  <div className="max-h-[32rem] overflow-auto rounded-md border bg-card">
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Beat</TableHead>
                          <TableHead>Slot</TableHead>
                          <TableHead>Voice</TableHead>
                          <TableHead>Note</TableHead>
                          <TableHead>Written value</TableHead>
                          <TableHead>Grid</TableHead>
                          <TableHead>Offset</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {hits.length ? (
                          hits.map((hit, index) => (
                            <TableRow key={`${hit.beat}-${hit.slot}-${index}`}>
                              <TableCell>{hit.beat ?? "—"}</TableCell>
                              <TableCell>{hit.slot ?? "—"}</TableCell>
                              <TableCell>{hit.instrument ?? "—"}</TableCell>
                              <TableCell>
                                {hit.articulation === "shot" ? "shot" : (hit.note ?? "—")}
                              </TableCell>
                              <TableCell>{hit.div_type ?? hit.note_value ?? "—"}</TableCell>
                              <TableCell>{hit.is_tuplet ? "tuplet" : "straight"}</TableCell>
                              <TableCell>
                                {hit.error_ms != null
                                  ? `${Number(hit.error_ms).toFixed(1)} ms`
                                  : "—"}
                              </TableCell>
                            </TableRow>
                          ))
                        ) : (
                          <TableRow>
                            <TableCell colSpan={7}>No hits landed on the grid.</TableCell>
                          </TableRow>
                        )}
                      </TableBody>
                    </Table>
                  </div>
                </TabsContent>

                <TabsContent value="timing" forceMount className={tab === "timing" ? "mt-2" : "hidden"}>
                  <canvas
                    ref={canvasRef}
                    className="timeline"
                    width={1100}
                    height={220}
                    aria-label="Hits plotted against the beat"
                  />
                </TabsContent>
              </Tabs>
            </section>
          )}
        </div>
      </main>
    </>
  )
}
