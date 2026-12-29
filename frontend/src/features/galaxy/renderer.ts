import { axisOf, type Particle, particles, stars } from './model'

export type View = 'galaxy' | 'chart'

const TILT = 1.02
const SPIN = 0.045 // radianos por segundo
const SHADES = 24
const TICKS = [0, 10, 100, 1_000, 10_000, 100_000]
const LILAC = [168, 132, 250] as const
const BLUE = [0, 101, 255] as const
const INK = '#111827'

const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2)
const clamp = (t: number) => Math.min(Math.max(t, 0), 1)
const mix = (a: number, b: number, t: number) => a + (b - a) * t

function shade(level: number) {
  const t = clamp((level - 0.12) / 0.55)
  const [r, g, b] = LILAC.map((c, i) => Math.round(mix(c, BLUE[i] ?? 0, t)))
  return `rgb(${r} ${g} ${b})`
}
const SHADE = Array.from({ length: SHADES }, (_, i) => shade(i / (SHADES - 1)))

/** O resultado real: estrela de quatro pontas na galáxia, ponto no gráfico. No
 * caminho, as pontas engordam até fechar o círculo. */
function real(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, round: number) {
  ctx.beginPath()
  if (round >= 1) {
    ctx.arc(x, y, r, 0, 7)
  } else {
    const c = r * round * 0.914
    ctx.moveTo(x, y - r)
    ctx.quadraticCurveTo(x + c, y - c, x + r, y)
    ctx.quadraticCurveTo(x + c, y + c, x, y + r)
    ctx.quadraticCurveTo(x - c, y + c, x - r, y)
    ctx.quadraticCurveTo(x - c, y - c, x, y - r)
  }
  ctx.fill()
}

type Options = { still: boolean; view: View; focus: number; angle?: number }

/** Desenha a galáxia e a transição dela para gráfico, sem depender do React. */
export class GalaxyRenderer {
  focus: number
  view: View
  angle: number
  paused = false

  private readonly ctx: CanvasRenderingContext2D
  private readonly xs = new Float32Array(particles.length)
  private readonly ys = new Float32Array(particles.length)
  /** Espaço embaixo do gráfico para os controles, quando ficam sobre ele. */
  private foot = 24
  private readonly still: boolean
  /** Destaque de cada Short, de 0 a 1: troca aos poucos, sem piscar. */
  private readonly emphasis = new Float32Array(stars.length)
  private width = 0
  private height = 0
  private frame = 0
  private last = 0
  private intro = 0
  private morph = 0
  private pointer = { x: 0, y: 0 }
  private lean = { x: 0, y: 0 }

  constructor(
    private readonly canvas: HTMLCanvasElement,
    ctx: CanvasRenderingContext2D,
    { still, view, focus, angle }: Options,
  ) {
    this.ctx = ctx
    this.still = still
    this.view = view
    this.focus = focus
    this.angle = angle ?? 0.55
    // A entrada só acontece uma vez; quem volta encontra tudo no lugar.
    if (still || angle !== undefined) this.intro = 1
    this.morph = view === 'chart' ? 1 : 0
    this.emphasis[focus] = 1
  }

  resize(width: number, height: number, controlsOnTop: boolean) {
    const ratio = Math.min(devicePixelRatio, 2)
    this.width = width
    this.height = height
    this.foot = controlsOnTop ? 190 : 24
    this.canvas.width = width * ratio
    this.canvas.height = height * ratio
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    // Mudar o tamanho apaga o canvas: sem isto, ele pisca a cada ajuste.
    this.draw()
  }

  start() {
    if (this.still || this.frame) return
    this.last = performance.now()
    const tick = (now: number) => {
      this.step(Math.min((now - this.last) / 1000, 0.05))
      this.last = now
      this.draw()
      this.frame = requestAnimationFrame(tick)
    }
    this.frame = requestAnimationFrame(tick)
  }

  stop() {
    cancelAnimationFrame(this.frame)
    this.frame = 0
  }

  /** Sem animação, cada mudança precisa de um desenho próprio. */
  update() {
    if (!this.still) return
    this.morph = this.view === 'chart' ? 1 : 0
    this.emphasis.fill(0)
    this.emphasis[this.focus] = 1
    this.draw()
  }

  point(x: number, y: number) {
    this.pointer = { x: x / this.width - 0.5, y: y / this.height - 0.5 }
  }

  /** Short mais perto do ponteiro; os resultados reais têm alcance maior. No
   * meio da passagem para o gráfico, nada está no lugar para ser apontado. */
  pick(x: number, y: number): number | null {
    if (this.intro < 1 || (this.morph > 0 && this.morph < 1)) return null
    let best = 1
    let found: number | null = null
    particles.forEach((p, i) => {
      const distance = Math.hypot((this.xs[i] ?? 0) - x, (this.ys[i] ?? 0) - y) / (p.real ? 26 : 12)
      if (distance < best) {
        best = distance
        found = p.star
      }
    })
    return found
  }

  private step(seconds: number) {
    this.intro = clamp(this.intro + seconds / 2.2)
    const target = this.view === 'chart' ? 1 : 0
    const change = seconds / 1.5
    this.morph = clamp(this.morph + Math.sign(target - this.morph) * change)
    if (Math.abs(target - this.morph) < change) this.morph = target
    if (!this.paused) this.angle += SPIN * seconds
    const fade = 1 - Math.exp(-seconds * 9)
    this.emphasis.forEach((value, i) => {
      this.emphasis[i] = value + ((i === this.focus ? 1 : 0) - value) * fade
    })
    this.lean.x += (this.pointer.x - this.lean.x) * 0.05
    this.lean.y += (this.pointer.y - this.lean.y) * 0.05
  }

  private locate(p: Particle, turn: number, tilt: number) {
    const { width: w, height: h } = this
    const morph = ease(clamp(this.morph * 1.45 - p.delay * 0.45))
    // Na chegada, cada ponto vem de longe e entra girando.
    const intro = 1 - (1 - clamp(this.intro * 1.5 - p.delay * 0.5)) ** 3
    const angle = turn - (1 - intro) * 1.6
    const reach = 1 + (1 - intro) * 1.4
    const x = (p.x * Math.cos(angle) - p.z * Math.sin(angle)) * reach
    const depth = (p.x * Math.sin(angle) + p.z * Math.cos(angle)) * reach
    const radius = Math.min(w * 0.47, h * 0.66)
    const near = 1 / (1 - depth * 0.24)
    const gx = w * 0.52 + x * radius * near
    const gy =
      h * (this.foot > 50 ? 0.43 : 0.5) +
      (depth * Math.cos(tilt) - p.y * Math.sin(tilt)) * radius * near
    const cx = this.chartX(p.axis)
    const cy = mix(44, h - this.foot, p.row)
    return { x: mix(gx, cx, morph), y: mix(gy, cy, morph), near: mix(near, 1, morph), morph, intro }
  }

  private chartX(axis: number) {
    return mix(this.width * (this.foot > 50 ? 0.14 : 0.05), this.width * 0.96, axis)
  }

  private draw() {
    const { ctx } = this
    ctx.clearRect(0, 0, this.width, this.height)
    if (this.morph > 0) this.drawAxis()
    const turn = this.angle + this.lean.x * 0.35
    const tilt = TILT + this.lean.y * 0.25
    const reals: number[] = []

    particles.forEach((p, i) => {
      const { x, y, near, morph, intro } = this.locate(p, turn, tilt)
      this.xs[i] = x
      this.ys[i] = y
      if (p.real) {
        reals.push(i, near, morph)
        return
      }
      const strong = this.emphasis[p.star] ?? 0
      ctx.globalAlpha = intro * mix(0.42, 1, strong) * clamp(near * 0.85)
      ctx.fillStyle = strong > 0.5 ? '#0052d1' : (SHADE[Math.round(p.level * (SHADES - 1))] ?? INK)
      // No gráfico, tamanho não quer dizer nada: todos os pontos ficam iguais.
      const size = mix(p.size * near * 1.95, 1.3, morph) * mix(1, 1.7, strong)
      ctx.beginPath()
      ctx.arc(x, y, size, 0, 7)
      ctx.fill()
    })

    for (let r = 0; r < reals.length; r += 3) {
      const [i = 0, near = 1, morph = 0] = reals.slice(r, r + 3)
      const x = this.xs[i] ?? 0
      const y = this.ys[i] ?? 0
      const strong = this.emphasis[particles[i]?.star ?? 0] ?? 0
      const radius = mix(mix(7, 15, strong) * near, mix(2.8, 5.5, strong), morph)
      if (morph > 0) {
        // Um anel claro separa o ponto real dos futuros da mesma linha.
        ctx.globalAlpha = morph
        ctx.fillStyle = '#ffffff'
        real(ctx, x, y, radius + 1.5, morph)
      }
      ctx.globalAlpha = this.intro * mix(mix(0.6, 1, strong), 1, morph)
      ctx.fillStyle = INK
      real(ctx, x, y, radius, morph)
    }
    ctx.globalAlpha = 1
  }

  private drawAxis() {
    const { ctx, height } = this
    ctx.globalAlpha = ease(this.morph)
    ctx.font = '13px "DM Sans Variable", sans-serif'
    ctx.textAlign = 'center'
    for (const tick of TICKS) {
      const x = this.chartX(axisOf(tick))
      ctx.fillStyle = 'rgb(17 24 39 / 0.1)'
      ctx.fillRect(x, 32, 1, height - this.foot - 20)
      ctx.fillStyle = '#374151'
      const label = tick.toLocaleString('pt-BR')
      const half = ctx.measureText(label).width / 2
      ctx.fillText(label, Math.min(x, this.width - half - 6), 22)
    }
  }
}
