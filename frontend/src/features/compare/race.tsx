import type { RankedItem } from '@/components/charts/ranked-intervals'
import { winShares } from '@/lib/futures'
import { cn } from '@/lib/utils'

/** Cem disputas: em cada uma, sai um futuro de cada criativo e o de mais
 * curtidas ganha o ponto. Mostra a incerteza sem falar em intervalo. */
export function Race({ items }: { items: RankedItem[] }) {
  const shares = winShares(items)
  const lanes = items.map((item, index) => ({ ...item, wins: shares[index] ?? 0 }))
  const most = Math.max(...shares)
  // Outros criativos: os pontos caem de novo.
  const key = items.map((i) => i.id).join('-')

  return (
    <div>
      <ol className="grid gap-5 [--fall:-16px]" aria-live="polite">
        {lanes.map((lane) => {
          const leader = lane.wins === most
          return (
            <li
              key={lane.id}
              className="grid grid-cols-[6.5rem_minmax(0,1fr)] items-center gap-x-5 sm:grid-cols-[9rem_minmax(0,1fr)]"
            >
              <span
                className={cn(
                  'text-6xl leading-none font-semibold tracking-[-0.05em] sm:text-7xl',
                  leader ? 'text-brand' : 'text-ink',
                )}
              >
                {lane.wins}
              </span>
              <div>
                <p className="line-clamp-2 text-[15px] leading-snug text-ink">
                  {lane.title}
                  <span className="sr-only">: venceu {lane.wins} de 100 simulações</span>
                </p>
                <div key={key} className="mt-2 flex min-h-3 flex-wrap gap-[3px]" aria-hidden="true">
                  {Array.from({ length: lane.wins }, (_, round) => (
                    <span
                      // biome-ignore lint/suspicious/noArrayIndexKey: a posição é a identidade
                      key={round}
                      className={cn(
                        'size-2.5 rounded-full motion-safe:animate-[land_0.7s_cubic-bezier(0.2,0.7,0.2,1)_backwards] sm:size-3',
                        leader ? 'bg-predicted' : 'bg-interval',
                      )}
                      style={{ animationDelay: `${round * 14}ms` }}
                    />
                  ))}
                </div>
              </div>
            </li>
          )
        })}
      </ol>
      <p className="mt-6 max-w-xl text-[13px] leading-relaxed text-muted">
        Em 100 simulações, quantas vezes cada Short teve mais curtidas que os outros. Um Short com
        intervalo mais largo pode vencer mais vezes, mesmo com previsão menor. A simulação supõe que
        o erro de um não depende do erro do outro.
      </p>
    </div>
  )
}
