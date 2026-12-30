const integer = new Intl.NumberFormat('pt-BR', { maximumFractionDigits: 0 })
const decimal = new Intl.NumberFormat('pt-BR', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
})
const signedPercent = new Intl.NumberFormat('pt-BR', {
  style: 'percent',
  maximumFractionDigits: 0,
  signDisplay: 'exceptZero',
})

export const formatLikes = (value: number) => integer.format(value)

/** Marca de eixo: 500, 1 mil, 50 mil, 2 mi. */
export function formatTick(value: number) {
  if (value >= 1_000_000) return `${integer.format(value / 1_000_000)} mi`
  if (value >= 1_000) return `${integer.format(value / 1_000)} mil`
  return integer.format(value)
}

export const formatTimes = (value: number) => `${decimal.format(value)}×`

/** Data em UTC, como a base guarda: 28/08/2026. */
export const formatDate = (iso: string) =>
  new Date(iso).toLocaleDateString('pt-BR', { timeZone: 'UTC' })

/** Contribuição em log como variação nas curtidas: 0,1 vira "+11%". */
export const formatEffect = (logEffect: number) => signedPercent.format(Math.expm1(logEffect))

export const formatShare = (part: number, total: number) =>
  `${integer.format((100 * part) / total)}%`
