import recorded from '@/data/recorded.json'
import type { Kind, Sector } from '@/lib/api'

export type RecordedShort = (typeof recorded.channels)[number]['shorts'][number]
export type RecordedChannel = Omit<(typeof recorded.channels)[number], 'sector' | 'kind'> & {
  sector: Sector
  kind: Kind
}
export type Outcome = 'inside' | 'above' | 'below'

export const channels = recorded.channels as RecordedChannel[]
export const allShorts = channels.flatMap((channel) => channel.shorts)

export function outcome({ low, high, real }: RecordedShort): Outcome {
  if (real > high) return 'above'
  return real < low ? 'below' : 'inside'
}

export const countInside = (shorts: RecordedShort[]) =>
  shorts.filter((short) => outcome(short) === 'inside').length

export const shortPath = (channel: RecordedChannel, short: RecordedShort) =>
  `/exemplos/${channel.id}/${short.id}`

export function findShort(channelId?: string, shortId?: string) {
  const channel = channels.find((c) => c.id === channelId)
  const short = channel?.shorts.find((s) => s.id === shortId)
  return channel && short ? { channel, short } : null
}
