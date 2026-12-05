export const VIEW_IDS = ['race', 'decision', 'experiments', 'validation', 'car'] as const

export function viewFromSearch(search: string): number {
  const view = new URLSearchParams(search).get('view')
  const index = VIEW_IDS.findIndex(id => id === view)
  return index < 0 ? 0 : index
}

export function urlForView(href: string, index: number): string {
  const url = new URL(href)
  const view = VIEW_IDS[index] ?? VIEW_IDS[0]
  url.searchParams.set('view', view)
  return `${url.pathname}${url.search}${url.hash}`
}
