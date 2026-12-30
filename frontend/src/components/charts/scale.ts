import { type ScaleLinear, scaleLinear } from 'd3-scale'

/**
 * Escala de curtidas em porcentagem da largura do gráfico.
 *
 * É logarítmica porque o modelo erra em proporção, não em unidades: numa
 * escala linear, um intervalo de 34 a 1.001 esconderia a previsão num canto.
 * Usa log(x + 1), como o alvo do modelo, para aceitar zero curtidas.
 */
export type LikesScale = (likes: number) => number

export function likesScale(values: number[], padding = 0.08): LikesScale {
  const logs = values.map(Math.log1p)
  const min = Math.min(...logs)
  const max = Math.max(...logs)
  const gap = Math.max(max - min, 0.5) * padding
  const scale: ScaleLinear<number, number> = scaleLinear([min - gap, max + gap], [0, 100])
  return (likes) => scale(Math.log1p(likes))
}

/** Marcas redondas dentro da escala, com um espaço mínimo (em %) entre elas. */
export function likesTicks(scale: LikesScale, minGap = 14): number[] {
  const round = [0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]
  const finer = [3, 30, 300, 3_000, 30_000, 300_000]
  const ticks: number[] = []
  for (const tick of [...round, ...finer]) {
    const x = scale(tick)
    if (x < 2 || x > 98) continue
    if (ticks.some((other) => Math.abs(scale(other) - x) < minGap)) continue
    ticks.push(tick)
  }
  return ticks.sort((a, b) => a - b)
}
