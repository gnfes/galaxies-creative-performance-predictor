import { Link, Outlet, ScrollRestoration, useLocation } from 'react-router'
import { cn } from '@/lib/utils'

const REPOSITORY = 'https://github.com/gnfes/galaxies-creative-performance-predictor'
const NAV = [
  { to: '/', label: 'Prever' },
  { to: '/comparar', label: 'Comparar' },
  { to: '/conferir', label: 'Conferir' },
  { to: '/resultados', label: 'Resultados' },
]

export function Layout() {
  const { pathname } = useLocation()
  // Os exemplos abrem a partir da tela de previsão.
  const current = pathname.startsWith('/exemplos') ? '/' : pathname
  return (
    <>
      <a
        href="#main"
        className="sr-only z-50 rounded-lg bg-ink px-4 py-2 text-white focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Ir para o conteúdo
      </a>
      <header className="sticky top-0 z-40 border-line/70 border-b bg-surface/85 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1320px] items-center justify-between gap-3 px-4 sm:grid sm:grid-cols-[1fr_auto_1fr] sm:px-8">
          <Link to="/" className="flex w-fit items-center gap-2.5 rounded-lg">
            <img src="/favicon.svg" alt="" className="size-7" />
            <span className="font-semibold tracking-[-0.02em] text-ink max-md:sr-only">
              Creative Predictor
            </span>
          </Link>
          <nav aria-label="Principal" className="flex sm:gap-1">
            {NAV.map(({ to, label }) => (
              <Link
                key={to}
                to={to}
                aria-current={to === current ? 'page' : undefined}
                className={cn(
                  'rounded-[9px] px-3 py-2 text-[15px] max-sm:px-2 max-sm:text-sm transition-colors hover:text-ink',
                  to === current && 'bg-brand-soft text-brand-strong',
                )}
              >
                {label}
              </Link>
            ))}
          </nav>
          <a
            href={REPOSITORY}
            className="justify-self-end rounded-[9px] bg-ink px-3.5 py-2 text-sm font-medium text-white shadow-button transition-colors hover:bg-body max-sm:hidden"
          >
            Ver o código
          </a>
        </div>
      </header>
      <main id="main" key={pathname} className="fade">
        <Outlet />
      </main>
      <footer className="mx-auto max-w-[1320px] px-4 pt-6 pb-10 text-[13px] text-muted sm:px-8">
        Inteli Academy × Galaxies
      </footer>
      <ScrollRestoration />
    </>
  )
}
