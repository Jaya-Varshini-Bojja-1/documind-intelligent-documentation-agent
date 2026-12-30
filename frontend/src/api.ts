export type Collection = {
  id: string
  slug: string
  name: string
  is_default: boolean
}

export type DocumentSummary = {
  id: string
  filename: string
  byte_size: number | null
  status: 'pending' | 'ready' | 'failed'
  error_message: string | null
  created_at: string
}

export type AskStatus = 'answered' | 'partial' | 'clarification_required' | 'abstained'

export type Claim = {
  claim_id: string
  text: string
  citation_ids: string[]
}

export type Citation = {
  citation_id: string
  chunk_id: string
  filename: string
  heading_path: string | null
  page_number: number | null
  section_kind: string | null
  openapi_method: string | null
  openapi_path: string | null
  excerpt: string | null
}

export type TraceEvent = {
  seq: number
  node: string
  status: string
  duration_ms: number
  decision: string | null
  retrieval_attempt: number | null
}

export type AskResult = {
  request_id: string
  status: AskStatus
  answer: string | null
  clarification_question: string | null
  abstention_reason: string | null
  claims: Claim[]
  citations: Citation[]
  trace: {
    retrieval_attempts: number
    repair_attempts: number
    events: TraceEvent[]
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      // Keep the status-based message when the body is not JSON.
    }
    throw new Error(detail)
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export const api = {
  defaultCollection: () => request<Collection>('/api/collections/default'),

  listDocuments: (collectionId: string) =>
    request<{ documents: DocumentSummary[] }>(
      `/api/collections/${collectionId}/documents`,
    ).then((body) => body.documents),

  uploadDocument: (collectionId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<DocumentSummary>(`/api/collections/${collectionId}/documents`, {
      method: 'POST',
      body: form,
    })
  },

  deleteDocument: (collectionId: string, documentId: string) =>
    request<void>(`/api/collections/${collectionId}/documents/${documentId}`, {
      method: 'DELETE',
    }),

  ask: (collectionId: string, question: string) =>
    request<AskResult>(`/api/collections/${collectionId}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    }),
}

export type AskEvent =
  | { type: 'step'; node: string }
  | { type: 'result'; result: AskResult }
  | { type: 'error'; detail: string }

/** Stream one question; `onEvent` runs for each step, then the result or error. */
export async function streamAsk(
  collectionId: string,
  question: string,
  onEvent: (event: AskEvent) => void,
): Promise<void> {
  const response = await fetch(`/api/collections/${collectionId}/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!response.ok || !response.body) {
    let detail = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      // Keep the status-based message when the body is not JSON.
    }
    throw new Error(detail)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() ?? ''
    for (const block of blocks) {
      const line = block.split('\n').find((l) => l.startsWith('data: '))
      if (line) onEvent(JSON.parse(line.slice('data: '.length)) as AskEvent)
    }
  }
}
