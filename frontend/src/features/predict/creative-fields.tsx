import { CalendarClock, Timer, Video, X } from 'lucide-react'
import type { ComparedCreative } from '@/lib/api'

export type CreativeDraft = {
  caption: string
  date: string
  duration: string
  video: File | null
}

const CHIP =
  'flex h-9 items-center gap-2 rounded-[9px] border border-line bg-page px-3 text-sm text-body transition-colors hover:border-line-strong has-focus-visible:outline-2 has-focus-visible:outline-brand [&_svg]:size-4 [&_svg]:shrink-0'

/** Amanhã às 18h, no formato do campo de data (sem fuso: hora do canal). */
function defaultDate() {
  const day = new Date()
  day.setDate(day.getDate() + 1)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${day.getFullYear()}-${pad(day.getMonth() + 1)}-${pad(day.getDate())}T18:00`
}

export const newDraft = (): CreativeDraft => ({
  caption: '',
  date: defaultDate(),
  duration: '30',
  video: null,
})

/** Os campos no formato da API, menos o vídeo, que vai como arquivo. */
export const toCreative = (draft: CreativeDraft) =>
  ({
    caption: draft.caption.trim(),
    planned_datetime: draft.date,
    duration_s: draft.video ? null : Number(draft.duration),
  }) satisfies ComparedCreative

type Props = {
  value: CreativeDraft
  onChange: (value: CreativeDraft) => void
  label: string
}

export function CaptionField({ value, onChange, label }: Props) {
  return (
    <label>
      <span className="sr-only">{label}</span>
      <textarea
        rows={2}
        value={value.caption}
        onChange={(e) => onChange({ ...value, caption: e.target.value })}
        placeholder="Escreva a legenda do Short, com as hashtags"
        className="field-sizing-content max-h-48 min-h-14 w-full resize-none bg-transparent px-1 text-[17px] text-ink outline-none placeholder:text-muted"
      />
    </label>
  )
}

/** Data, vídeo e, sem vídeo, a duração. */
export function CreativeChips({ value, onChange }: Omit<Props, 'label'>) {
  const { date, duration, video } = value
  return (
    <>
      <label className={CHIP}>
        <CalendarClock aria-hidden="true" />
        <span className="sr-only">Data e hora de publicação, no horário do canal</span>
        <input
          type="datetime-local"
          required
          value={date}
          onChange={(e) => onChange({ ...value, date: e.target.value })}
          className="bg-transparent text-ink outline-none"
        />
      </label>
      {video ? (
        <span className={CHIP}>
          <Video aria-hidden="true" />
          <span className="max-w-40 truncate text-ink">{video.name}</span>
          <button
            type="button"
            aria-label="Remover vídeo"
            onClick={() => onChange({ ...value, video: null })}
          >
            <X />
          </button>
        </span>
      ) : (
        <>
          <label className={CHIP}>
            <Video aria-hidden="true" />
            Anexar vídeo
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/webm"
              className="sr-only"
              onChange={(e) => onChange({ ...value, video: e.target.files?.[0] ?? null })}
            />
          </label>
          <label className={CHIP}>
            <Timer aria-hidden="true" />
            <span className="sr-only">Duração em segundos</span>
            <input
              type="number"
              required
              min={1}
              max={180}
              value={duration}
              onChange={(e) => onChange({ ...value, duration: e.target.value })}
              className="w-9 bg-transparent text-right text-ink outline-none [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none"
            />
            s
          </label>
        </>
      )}
    </>
  )
}
