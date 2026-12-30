import type { RankedItem } from '@/components/charts/ranked-intervals'
import { futures } from '@/lib/futures'

type Interval = Pick<RankedItem, 'low' | 'high'>

export const overlaps = (a: Interval, b: Interval) => a.low <= b.high && b.low <= a.high

/** Quem vence não passa de 55 em 100 disputas: é quase cara ou coroa. Compara
 * todos os pares de futuros, sem sorteio, com a mesma conta de `agent/graph.py`,
 * para o texto do LLM e a tela concordarem. */
export function isTie(a: RankedItem, b: RankedItem) {
  const others = futures(b)
  let wins = 0
  for (const x of futures(a)) {
    for (const y of others) wins += x > y ? 1 : x === y ? 0.5 : 0
  }
  const share = wins / (others.length * others.length)
  return Math.max(share, 1 - share) < 0.555
}

/** Pares em que quem vem antes na previsão também teve mais curtidas. Empates
 * não contam, como em `demo.pairwise_hits`. */
export function pairsInOrder(items: Pick<RankedItem, 'real'>[]) {
  let right = 0
  let total = 0
  items.forEach((first, i) => {
    for (const second of items.slice(i + 1)) {
      if (first.real === undefined || second.real === undefined || first.real === second.real) {
        continue
      }
      total += 1
      if (first.real > second.real) right += 1
    }
  })
  return { right, total }
}

/** A ordem do modelo é a do desempenho relativo ao canal. Diz se ela coincide
 * com a das curtidas previstas. */
export const ordersAgree = (items: Pick<RankedItem, 'predicted'>[]) =>
  items.every((item, i) => i === 0 || (items[i - 1]?.predicted ?? 0) >= item.predicted)
