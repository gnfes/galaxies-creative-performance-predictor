import { expect, test } from 'vitest'
import { likesScale, likesTicks } from './scale'

test('a escala aceita zero curtidas e mantém tudo dentro do gráfico', () => {
  const scale = likesScale([0, 43])
  expect(scale(0)).toBeGreaterThan(0)
  expect(scale(43)).toBeLessThan(100)
})

test('valores iguais não quebram a escala', () => {
  expect(likesScale([10, 10])(10)).toBeCloseTo(50)
})

test('as marcas do eixo saem em ordem e sem se encostar', () => {
  const scale = likesScale([34, 10_100])
  const ticks = likesTicks(scale)
  expect(ticks).toEqual([...ticks].sort((a, b) => a - b))
  const gaps = ticks.slice(1).map((tick, i) => scale(tick) - scale(ticks[i] as number))
  expect(Math.min(...gaps)).toBeGreaterThanOrEqual(14)
})
