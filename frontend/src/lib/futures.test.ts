import { expect, test } from 'vitest'
import { FUTURES, futures, winShares } from './futures'

const chevrolet = { predicted: 137, low: 34, high: 1001 }

test('80 dos 100 futuros ficam dentro do intervalo, 10 abaixo e 10 acima', () => {
  const values = futures(chevrolet)
  expect(values).toHaveLength(FUTURES)
  expect(values.filter((v) => v < chevrolet.low)).toHaveLength(10)
  expect(values.filter((v) => v > chevrolet.high)).toHaveLength(10)
  expect(values).toEqual([...values].sort((a, b) => a - b))
})

test('os futuros nunca têm curtidas negativas', () => {
  expect(Math.min(...futures({ predicted: 4, low: 0, high: 13 }))).toBeGreaterThanOrEqual(0)
})

test('as disputas somam 100 e favorecem o criativo melhor', () => {
  const [best = 0, other = 0] = winShares([{ predicted: 500, low: 200, high: 1200 }, chevrolet])
  expect(best + other).toBe(100)
  expect(best).toBeGreaterThan(60)
})

test('criativos iguais dividem as disputas', () => {
  const [first] = winShares([chevrolet, chevrolet])
  expect(first).toBeGreaterThanOrEqual(49)
  expect(first).toBeLessThanOrEqual(51)
})
