import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createBrowserRouter, type RouteObject, RouterProvider } from 'react-router'
import { TooltipProvider } from '@/components/ui/tooltip'
import { BacktestPage } from '@/features/backtest/backtest-page'
import { ComparePage } from '@/features/compare/compare-page'
import { ExamplePage } from '@/features/examples/example-page'
import { PredictPage } from '@/features/predict/predict-page'
import { ResultsPage } from '@/features/results/results-page'
import { Layout } from './layout'
import { NotFoundPage } from './not-found-page'

export const routes: RouteObject[] = [
  {
    element: <Layout />,
    children: [
      { index: true, element: <PredictPage /> },
      { path: 'exemplos/:channelId/:shortId', element: <ExamplePage /> },
      { path: 'comparar', element: <ComparePage /> },
      { path: 'conferir', element: <BacktestPage /> },
      { path: 'resultados', element: <ResultsPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
]

const router = createBrowserRouter(routes)
// Sem nova tentativa: se a API não responde, a tela já abre como demonstração.
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    // O último resultado continua lá quando a pessoa volta para a página.
    mutations: { gcTime: Number.POSITIVE_INFINITY },
  },
})

export function App({ appRouter = router }: { appRouter?: typeof router }) {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider delayDuration={150}>
        <RouterProvider router={appRouter} />
      </TooltipProvider>
    </QueryClientProvider>
  )
}
