import '@testing-library/jest-dom/vitest'
import { vi } from 'vitest'

// O jsdom não tem estas APIs, que o Radix e o cmdk usam.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
}
Element.prototype.scrollIntoView ??= () => {}
globalThis.IntersectionObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof IntersectionObserver
globalThis.matchMedia ??= (() => ({ matches: true })) as unknown as typeof matchMedia
HTMLCanvasElement.prototype.getContext = () => null
// O número animado usa animações que o jsdom não implementa.
vi.mock('@number-flow/react', () => ({
  default: ({ value }: { value: number }) => value.toLocaleString('pt-BR'),
}))
