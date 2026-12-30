import type { RankedItem } from '@/components/charts/ranked-intervals'
import { Race } from './race'
import { isTie, ordersAgree, overlaps } from './verdict'

function VerdictText({ items }: { items: RankedItem[] }) {
  const [first, second] = items
  if (!first || !second) return null
  if (ordersAgree(items) && isTie(first, second)) {
    return (
      <p className="max-w-2xl text-lg leading-relaxed">
        <strong className="font-semibold text-ink">Empate técnico</strong> entre {first.title} e{' '}
        {second.title}. O modelo não vê diferença clara entre os dois.
      </p>
    )
  }
  return (
    <p className="max-w-2xl text-lg leading-relaxed">
      <strong className="font-semibold text-ink">{first.title}</strong> tende a render mais.{' '}
      {overlaps(first, second)
        ? 'Mas o intervalo dele cruza com o do segundo: a diferença não é clara, então use a ordem como indício, não como certeza.'
        : 'O intervalo dele não cruza com o do segundo, então a diferença é clara.'}
    </p>
  )
}

/** A conclusão e as disputas. As disputas comparam curtidas, e a ordem do
 * modelo é relativa ao histórico: quando as duas discordam, só a ordem vale. */
export function Verdict({ items }: { items: RankedItem[] }) {
  const agrees = ordersAgree(items)
  return (
    <>
      <VerdictText items={items} />
      {agrees ? (
        <div className="mt-7 mb-9">
          <Race items={items} />
        </div>
      ) : (
        <p className="mt-2 mb-6 max-w-2xl text-[15px] leading-relaxed">
          O histórico do canal era outro na data de cada Short, então a ordem de desempenho não é a
          mesma das curtidas previstas. Por isso esta comparação não tem as cem disputas.
        </p>
      )}
    </>
  )
}
