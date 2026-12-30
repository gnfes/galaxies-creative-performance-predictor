import { useState } from 'react'
import { RankedIntervals, type RankedItem } from '@/components/charts/ranked-intervals'
import { Card, CardTitle } from '@/components/ui/card'
import { channels, type RecordedChannel } from '@/features/examples/data'
import { SECTOR_LABELS } from '@/lib/labels'
import { useUrlState } from '@/lib/use-url-state'
import { pairsInOrder } from './verdict'
import { Verdict } from './verdict-view'

const MAX = 4
/** Canal e Shorts escolhidos em um valor só, como `chevroletbrasil.1.3.2`. */
const write = (channelId: string, ids: string[]) => [channelId, ...ids].join('.')
const firstOf = (channel?: RecordedChannel) =>
  write(channel?.id ?? '', channel?.shorts.slice(0, 3).map((s) => s.id) ?? [])
const byId = (id?: string) => channels.find((c) => c.id === id)

/** Comparação com os Shorts já previstos: funciona sem a API. */
export function RecordedComparison() {
  const [choice, setChoice] = useUrlState('shorts', firstOf(byId('chevroletbrasil')))
  const [channelId, ...selected] = choice.split('.')
  const channel = byId(channelId) ?? channels[0]
  const [showReal, setShowReal] = useState(true)
  if (!channel) return null

  const chosen = channel.shorts.filter((s) => selected.includes(s.id)).slice(0, MAX)
  const items: RankedItem[] = chosen.map(({ real, ...short }) =>
    showReal ? { ...short, real } : short,
  )
  const { right, total } = pairsInOrder(items)

  function toggle(id: string) {
    const ids = selected.includes(id) ? selected.filter((i) => i !== id) : [...selected, id]
    setChoice(write(channel?.id ?? '', ids))
  }

  return (
    <section
      aria-labelledby="recorded"
      className="grid items-start gap-5 lg:grid-cols-[20rem_minmax(0,1fr)]"
    >
      <Card>
        <h2 id="recorded" className="text-[17px]">
          Shorts já previstos
        </h2>
        <label className="mt-4 grid grid-cols-[minmax(0,1fr)] gap-1 text-[13px]">
          Canal
          <select
            value={channel.id}
            onChange={(e) => setChoice(firstOf(byId(e.target.value)))}
            className="h-10 rounded-[9px] border border-line bg-page px-3 text-[15px] text-ink"
          >
            {channels.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({SECTOR_LABELS[c.sector]})
              </option>
            ))}
          </select>
        </label>
        <fieldset className="mt-5">
          <legend className="text-[13px]">Escolha de 2 a {MAX} Shorts</legend>
          <div className="mt-2 grid gap-1">
            {channel.shorts.map((short) => {
              const checked = selected.includes(short.id)
              return (
                <label
                  key={short.id}
                  className="flex gap-2.5 rounded-lg px-2 py-2 text-sm leading-snug text-ink transition-colors hover:bg-page has-checked:bg-brand-soft has-disabled:cursor-not-allowed has-disabled:text-muted"
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={!checked && selected.length >= MAX}
                    onChange={() => toggle(short.id)}
                    className="mt-0.5 size-4 shrink-0 accent-brand"
                  />
                  {short.title}
                </label>
              )
            })}
          </div>
        </fieldset>
        <label className="mt-4 flex gap-2.5 border-line border-t px-2 pt-4 text-sm">
          <input
            type="checkbox"
            checked={showReal}
            onChange={(e) => setShowReal(e.target.checked)}
            className="mt-0.5 size-4 shrink-0 accent-brand"
          />
          Mostrar as curtidas reais
        </label>
      </Card>

      <Card aria-live="polite">
        <CardTitle>Ordem prevista pelo modelo</CardTitle>
        {items.length < 2 ? (
          <p className="mt-3 text-[15px]">Escolha pelo menos dois Shorts para comparar.</p>
        ) : (
          <>
            <div className="mt-2 mb-6">
              <Verdict items={items} />
              {total > 0 && (
                <p className="mt-2 text-[15px]">
                  Pelas curtidas reais, o modelo acertou a ordem em {right} de {total}{' '}
                  {total === 1 ? 'par' : 'pares'}.
                </p>
              )}
            </div>
            <RankedIntervals items={items} />
            <p className="mt-3 text-[13px] text-muted">
              A ordem é a do desempenho previsto em relação ao histórico do canal na data de cada
              Short, que pode diferir da ordem em curtidas.
            </p>
          </>
        )}
      </Card>
    </section>
  )
}
