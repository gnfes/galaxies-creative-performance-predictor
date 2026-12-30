import { ArrowRight, Pause, Play } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { Mark, Star } from '@/components/charts/marks'
import { Segmented } from '@/components/ui/segmented'
import { shortPath } from '@/features/examples/data'
import { formatLikes } from '@/lib/format'
import { particleCount, stars } from './model'
import { GalaxyRenderer, type View } from './renderer'

const VIEWS = [
  { value: 'galaxy', label: 'Galáxia' },
  { value: 'chart', label: 'Gráfico' },
] satisfies { value: View; label: string }[]

const CAPTIONS: Record<View, string> = {
  galaxy:
    'Cada estrela mostra quantas curtidas um Short teve, e os pontos, 100 resultados que o modelo simulou para ele. Mais perto do centro, mais curtidas.',
  chart:
    'Cada linha é um Short. O ponto preto mostra quantas curtidas ele teve, e os outros, 100 resultados que o modelo simulou. A escala é logarítmica.',
}

// Sem ninguém apontando, a galáxia apresenta um Short de cada vez, entre acertos
// e erros. Abre com um caso comum, e não com o maior erro.
const TOUR = [
  'camilagaio/4',
  'chevroletbrasil/1',
  'jeepdobrasil/3',
  'hennesandmauritz/3',
  'alinibosko/1',
]
const tour = TOUR.map((path) =>
  stars.findIndex(({ channel, short }) => `${channel.id}/${short.id}` === path),
).filter((index) => index >= 0)

// Quem abre um Short e volta encontra a galáxia como deixou, sem repetir a entrada.
const memory = {
  view: 'galaxy' as View,
  paused: false,
  focus: tour[0] ?? 0,
  stop: 0,
  angle: undefined as number | undefined,
}

export function Galaxy() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const renderer = useRef<GalaxyRenderer>(null)
  const navigate = useNavigate()
  const [still] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [view, setView] = useState(memory.view)
  const [paused, setPaused] = useState(still || memory.paused)
  const [focus, setFocus] = useState(memory.focus)
  const [hovering, setHovering] = useState(false)
  const star = stars[focus]

  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context) return
    const galaxy = new GalaxyRenderer(element, context, { still, ...memory })
    renderer.current = galaxy
    // A partir deste tamanho, os controles ficam sobre o desenho.
    const wide = matchMedia('(min-width: 64rem)')
    const resize = new ResizeObserver(() =>
      galaxy.resize(element.clientWidth, element.clientHeight, wide.matches),
    )
    resize.observe(element)
    // Fora da vista, não gasta bateria.
    const visibility = new IntersectionObserver(([entry]) => {
      if (entry?.isIntersecting) galaxy.start()
      else galaxy.stop()
    })
    visibility.observe(element)
    return () => {
      memory.angle = galaxy.angle
      resize.disconnect()
      visibility.disconnect()
      galaxy.stop()
    }
  }, [still])

  useEffect(() => {
    Object.assign(memory, { view, focus, paused })
    if (!renderer.current) return
    // Com o ponteiro em cima, a galáxia espera: o alvo não foge do clique.
    Object.assign(renderer.current, { view, focus, paused: paused || hovering })
    renderer.current.update()
  }, [view, paused, focus, hovering])

  // biome-ignore lint/correctness/useExhaustiveDependencies: cada Short novo reinicia a contagem
  useEffect(() => {
    if (paused || hovering) return
    const timer = setTimeout(() => {
      memory.stop = (memory.stop + 1) % tour.length
      setFocus(tour[memory.stop] ?? 0)
    }, 5000)
    return () => clearTimeout(timer)
  }, [paused, hovering, focus, view])

  function pick(event: React.PointerEvent) {
    const box = event.currentTarget.getBoundingClientRect()
    const x = event.clientX - box.left
    const y = event.clientY - box.top
    renderer.current?.point(x, y)
    return renderer.current?.pick(x, y) ?? null
  }

  function point(event: React.PointerEvent) {
    const found = pick(event)
    setHovering(found !== null)
    if (found !== null) setFocus(found)
  }

  return (
    <div className="relative flex h-full flex-col">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${stars.length} Shorts, cada um com 100 resultados simulados: ${formatLikes(particleCount)} pontos. ${CAPTIONS[view]} As mesmas previsões estão na lista abaixo.`}
        className={`h-88 w-full touch-pan-y lg:h-full ${hovering ? 'cursor-pointer' : ''}`}
        onPointerMove={point}
        onPointerLeave={() => setHovering(false)}
        onPointerUp={(e) => {
          // No toque, o primeiro toque mostra o cartão; o link dele abre a página.
          if (e.pointerType !== 'mouse') point(e)
          else if (e.button === 0 && hovering && star) navigate(shortPath(star.channel, star.short))
        }}
      />
      <div className="pointer-events-none flex flex-wrap items-end justify-between gap-4 px-4 pb-6 sm:px-8 lg:absolute lg:inset-x-0 lg:flex-nowrap lg:bottom-6 lg:p-0 lg:pr-8 lg:pl-[14%]">
        <div className="pointer-events-auto grid shrink-0 gap-3 lg:max-xl:max-w-52">
          <p className="min-h-[4lh] lg:max-xl:min-h-[6lh] max-w-76 text-[13px] leading-relaxed">
            {CAPTIONS[view]}
          </p>
          <div className="flex items-center gap-2">
            <Segmented label="Forma" options={VIEWS} value={view} onChange={setView} />
            {!still && (
              <button
                type="button"
                aria-label={paused ? 'Continuar a animação' : 'Pausar a animação'}
                onClick={() => setPaused((p) => !p)}
                className="grid size-10 place-items-center rounded-xl bg-sunken text-body transition-colors hover:text-ink [&_svg]:size-4"
              >
                {paused ? <Play /> : <Pause />}
              </button>
            )}
          </div>
        </div>
        {star && (
          <Link
            to={shortPath(star.channel, star.short)}
            className="group pointer-events-auto w-full rounded-2xl border border-line bg-surface/85 p-4 text-left shadow-float backdrop-blur-md sm:w-72 lg:min-w-0"
          >
            <span key={focus} className="fade block">
              <span className="flex items-center justify-between gap-3 text-[13px] text-muted">
                {star.channel.name}
                <ArrowRight
                  className="size-4 transition-transform group-hover:translate-x-0.5"
                  aria-hidden="true"
                />
              </span>
              <span className="mt-1 line-clamp-2 min-h-[2lh] text-[15px] leading-snug text-ink">
                {star.short.title}
              </span>
              <span className="mt-3 flex gap-5 text-[13px]">
                <span className="flex items-center gap-1.5">
                  <Mark kind="predicted" className="size-2.5" />
                  previsto {formatLikes(star.short.predicted)}
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="grid size-3.5 place-items-center">
                    {view === 'galaxy' ? <Star /> : <Mark kind="real" className="size-2.5" />}
                  </span>
                  fez {formatLikes(star.short.real)}
                </span>
              </span>
            </span>
          </Link>
        )}
      </div>
    </div>
  )
}
