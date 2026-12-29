/**
 * Os "100 futuros" de uma previsão.
 *
 * O modelo entrega três números: a previsão e as pontas do intervalo de 80%
 * (percentis 10 e 90). Aqui eles viram 100 resultados igualmente prováveis, com
 * uma curva normal de cada lado da previsão, em log. É uma simulação para
 * leitura, e a tela avisa: 10 pontos ficam abaixo do intervalo, 80 dentro e 10
 * acima. A ideia vem dos "quantile dotplots" (Kay et al., 2016): contar pontos é
 * mais fácil do que ler uma faixa.
 */
export const FUTURES = 100

const Z90 = 1.2815515655446004

/** Inversa da normal padrão (aproximação de Acklam, região central e caudas). */
function normalQuantile(p: number): number {
  if (p > 0.5) return -normalQuantile(1 - p)
  if (p < 0.02425) {
    const q = Math.sqrt(-2 * Math.log(p))
    return (
      (((((-0.007784894002430293 * q - 0.3223964580411365) * q - 2.400758277161838) * q -
        2.549732539343734) *
        q +
        4.374664141464968) *
        q +
        2.938163982698783) /
      ((((0.007784695709041462 * q + 0.3224671290700398) * q + 2.445134137142996) * q +
        3.754408661907416) *
        q +
        1)
    )
  }
  const q = p - 0.5
  const r = q * q
  return (
    ((((((-39.69683028665376 * r + 220.9460984245205) * r - 275.9285104469687) * r +
      138.357751867269) *
      r -
      30.66479806614716) *
      r +
      2.506628277459239) *
      q) /
    (((((-54.47609879822406 * r + 161.5858368580409) * r - 155.6989798598866) * r +
      66.80131188771972) *
      r -
      13.28068155288572) *
      r +
      1)
  )
}

const QUANTILES = Array.from({ length: FUTURES }, (_, i) => normalQuantile((i + 0.5) / FUTURES))

export type Interval = { predicted: number; low: number; high: number }

/** Curtidas de cada futuro, em ordem crescente. */
export function futures({ predicted, low, high }: Interval): number[] {
  const center = Math.log1p(predicted)
  const below = Math.max(center - Math.log1p(low), 0) / Z90
  const above = Math.max(Math.log1p(high) - center, 0) / Z90
  return QUANTILES.map((z) => Math.max(Math.expm1(center + z * (z < 0 ? below : above)), 0))
}

/** Gerador pseudoaleatório com semente (mulberry32): a mesma tela sempre
 * mostra os mesmos sorteios. */
export function seededRandom(seed: number) {
  let state = seed
  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** De cada 100 disputas entre os criativos, quantas cada um vence. Cada disputa
 * sorteia um futuro de cada um, de forma independente. São 20 mil sorteios,
 * para o acaso não mudar o resultado, e a soma é sempre 100. */
export function winShares(items: Interval[], draws = 20_000): number[] {
  const random = seededRandom(7)
  const outcomes = items.map((item) => futures(item))
  const wins = items.map(() => 0)
  for (let draw = 0; draw < draws; draw++) {
    const drawn = outcomes.map(
      // A fração desempata futuros de criativos parecidos.
      (outcome) => (outcome[Math.floor(random() * FUTURES)] ?? 0) + random() * 1e-6,
    )
    const winner = drawn.indexOf(Math.max(...drawn))
    wins[winner] = (wins[winner] ?? 0) + 1
  }
  // Maiores restos: arredonda sem perder nem inventar disputa.
  const exact = wins.map((count) => (count / draws) * 100)
  const shares = exact.map(Math.floor)
  const left = 100 - shares.reduce((sum, share) => sum + share, 0)
  const byRest = [...exact.keys()].sort((a, b) => ((exact[b] ?? 0) % 1) - ((exact[a] ?? 0) % 1))
  for (const index of byRest.slice(0, left)) shares[index] = (shares[index] ?? 0) + 1
  return shares
}
