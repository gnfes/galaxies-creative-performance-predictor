import type { RankedItem } from '@/components/charts/ranked-intervals'
import { Race } from './race'
import { isTie, ordersAgree, overlaps } from './verdict'

function VerdictText({ items }: { items: RankedItem[] }) {
  const [first, second] = items
  if (!first || !second) return null
  if (ordersAgree(items) && isTie(first, second)) {
    return (
      <p className="max-w-2xl text-lg leading-relaxed">
        <strong className="font-semibold text-ink">Empate técnico</strong>. Entre {first.title} e{' '}
        {second.title}, o modelo não vê diferença clara.
      </p>
    )
  }
  return (
    <p className="max-w-2xl text-lg leading-relaxed">
      <strong className="font-semibold text-ink">{first.title}</strong> deve ter o melhor
      desempenho.{' '}
      {overlaps(first, second)
        ? 'O intervalo dele cruza com o do segundo, então a ordem entre os dois pode se inverter.'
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
          O histórico do canal mudou entre uma data e outra, então a ordem por desempenho não é a
          mesma das curtidas previstas. Por isso a simulação de curtidas não aparece aqui.
        </p>
      )}
    </>
  )
}
