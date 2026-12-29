import { expect, test, vi } from 'vitest'
import { particles, stars } from './model'
import { GalaxyRenderer, type View } from './renderer'

/** Canvas de mentira que conta as formas desenhadas. */
function draw(view: View) {
  const calls: Record<string, number> = {}
  const context = new Proxy({} as Record<string, unknown>, {
    get: (_, name: string) =>
      vi.fn(() => {
        calls[name] = (calls[name] ?? 0) + 1
        return { width: 20 }
      }),
    set: () => true,
  }) as unknown as CanvasRenderingContext2D
  const galaxy = new GalaxyRenderer(document.createElement('canvas'), context, {
    still: true,
    view,
    focus: 0,
  })
  galaxy.resize(900, 700, true)
  return calls
}

test('na galáxia, cada resultado real é uma estrela', () => {
  expect(draw('galaxy').quadraticCurveTo).toBe(stars.length * 4)
})

test('no gráfico, tudo é ponto', () => {
  const calls = draw('chart')
  expect(calls.quadraticCurveTo).toBeUndefined()
  // Os futuros, os resultados reais e o anel de cada resultado.
  expect(calls.arc).toBe(particles.length + stars.length)
})
