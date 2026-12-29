import { channels, type RecordedChannel, type RecordedShort } from '@/features/examples/data'
import { FUTURES, futures, seededRandom } from '@/lib/futures'

export type Star = { channel: RecordedChannel; short: RecordedShort }

const ARMS = ['moda', 'beleza', 'automotivo'] as const
const MAX_LOG = Math.log1p(100_000)
const levelOf = (likes: number) => Math.min(Math.log1p(likes) / MAX_LOG, 1)

/** Os 61 Shorts, um setor por braço da galáxia. */
export const stars: Star[] = channels.flatMap((channel) =>
  channel.shorts.map((short) => ({ channel, short })),
)

const AXIS_LOG = Math.log1p(
  Math.max(...stars.flatMap(({ short }) => [...futures(short), short.real])),
)
/** Posição no eixo logarítmico, de 0 ao maior valor desenhado. */
export const axisOf = (likes: number) => Math.log1p(likes) / AXIS_LOG

/** Linhas da vista de gráfico: do mais ao menos curtido na previsão. */
const rowOf = new Map(
  [...stars.keys()]
    .sort((a, b) => (stars[b]?.short.predicted ?? 0) - (stars[a]?.short.predicted ?? 0))
    .map((star, row) => [star, row]),
)

export type Particle = {
  star: number
  /** O resultado real, e não um futuro simulado. */
  real: boolean
  /** 0 = nenhuma curtida, 1 = cem mil ou mais. */
  level: number
  /** Posição no eixo do gráfico, sem o teto de cem mil. */
  axis: number
  /** Posição na galáxia, com raio perto de 1. */
  x: number
  y: number
  z: number
  row: number
  size: number
  delay: number
}

function place(level: number, arm: number, lane: number, random: () => number) {
  const gauss = () => (random() + random() + random() - 1.5) / 1.5
  // Mais curtidas, mais perto do centro.
  const radius = 0.06 + 1.12 * (1 - level) ** 1.35
  const spread = 0.05 + 0.1 * radius
  const angle = (arm * 2 * Math.PI) / ARMS.length + 3.5 * radius + lane * 0.62
  return {
    x: Math.cos(angle) * radius + gauss() * spread,
    z: Math.sin(angle) * radius + gauss() * spread,
    y: gauss() * (0.16 * (1 - Math.min(radius, 1)) + 0.025),
  }
}

function build(): Particle[] {
  const random = seededRandom(61)
  return stars.flatMap(({ channel, short }, star) => {
    const arm = ARMS.indexOf(channel.sector)
    const lane = random() - 0.5
    const row = (rowOf.get(star) ?? 0) / (stars.length - 1)
    const particle = (likes: number, real: boolean): Particle => {
      const level = levelOf(likes)
      return {
        star,
        real,
        level,
        axis: axisOf(likes),
        row,
        ...place(level, arm, lane, random),
        size: real ? 1 : 0.55 + 0.75 * random() ** 3,
        delay: random(),
      }
    }
    return [...futures(short).map((likes) => particle(likes, false)), particle(short.real, true)]
  })
}

export const particles = build()
export const particleCount = stars.length * FUTURES
