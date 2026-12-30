import { useEffect, useRef, useState, type FormEvent } from 'react'
import { streamAsk, type AskResult } from '../api'
import { AnswerView } from './AnswerView'

type Turn = {
  id: number
  question: string
  steps: string[]
  result: AskResult | null
  error: string | null
  pending: boolean
}

// The agent's graph nodes, in the order they usually run, with plain labels.
const LABELS: Record<string, string> = {
  analyze: 'Understanding the question',
  retrieve: 'Searching the documents',
  grade: 'Checking the evidence',
  retrieval_decision: 'Deciding the next step',
  generate: 'Writing the answer',
  verify: 'Verifying each claim',
  finalize: 'Assembling the response',
}

const NEXT: Record<string, string> = {
  analyze: 'retrieve',
  retrieve: 'grade',
  grade: 'retrieval_decision',
  retrieval_decision: 'generate',
  generate: 'verify',
  verify: 'finalize',
}

export function ChatPanel({ collectionId }: { collectionId: string }) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [question, setQuestion] = useState('')
  const nextId = useRef(1)
  const bottom = useRef<HTMLDivElement>(null)
  const busy = turns.some((turn) => turn.pending)

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth' })
  }, [turns])

  function update(id: number, change: (turn: Turn) => Turn) {
    setTurns((all) => all.map((turn) => (turn.id === id ? change(turn) : turn)))
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const text = question.trim()
    if (!text || busy) return
    const id = nextId.current++
    setQuestion('')
    setTurns((all) => [
      ...all,
      { id, question: text, steps: [], result: null, error: null, pending: true },
    ])
    try {
      await streamAsk(collectionId, text, (ev) => {
        if (ev.type === 'step') {
          update(id, (turn) => ({ ...turn, steps: [...turn.steps, ev.node] }))
        } else if (ev.type === 'result') {
          update(id, (turn) => ({ ...turn, result: ev.result, pending: false }))
        } else {
          update(id, (turn) => ({ ...turn, error: ev.detail, pending: false }))
        }
      })
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Question failed'
      update(id, (turn) => ({ ...turn, error: message, pending: false }))
    }
  }

  return (
    <section className="mx-auto flex h-[calc(100vh-88px)] max-w-3xl flex-col">
      <div className="flex-1 space-y-6 overflow-y-auto px-2 pb-4">
        {turns.length === 0 && (
          <p className="pt-16 text-center text-sm text-slate-500">
            Ask a question about the documents you have uploaded.
          </p>
        )}
        {turns.map((turn) => (
          <div key={turn.id} className="space-y-3">
            <p className="ml-auto max-w-[85%] rounded-lg bg-sky-700 px-4 py-2 text-sm">
              {turn.question}
            </p>
            {turn.pending && <Progress steps={turn.steps} />}
            {turn.error && (
              <p className="rounded border border-red-800 bg-red-950 p-4 text-sm text-red-200">
                {turn.error}
              </p>
            )}
            {turn.result && <AnswerView result={turn.result} />}
          </div>
        ))}
        <div ref={bottom} />
      </div>

      <form onSubmit={(event) => void submit(event)} className="flex gap-2 pt-3">
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          maxLength={2000}
          placeholder="Ask a question about your documents"
          className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-4 py-3 text-sm outline-none focus:border-sky-500"
        />
        <button
          type="submit"
          disabled={busy || !question.trim()}
          className="rounded bg-sky-600 px-5 py-3 text-sm font-medium hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? 'Working…' : 'Ask'}
        </button>
      </form>
    </section>
  )
}

function Progress({ steps }: { steps: string[] }) {
  const last = steps[steps.length - 1]
  const current = last === undefined ? 'analyze' : NEXT[last]
  return (
    <ol className="space-y-1 rounded-lg border border-slate-800 bg-slate-900 p-4 text-sm">
      {steps.map((node, index) => (
        <li key={index} className="text-slate-400">
          <span className="text-emerald-400">✓</span> {LABELS[node] ?? node}
        </li>
      ))}
      {current && (
        <li className="flex items-center gap-2 text-sky-200">
          <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
          {LABELS[current] ?? 'Working'}…
        </li>
      )}
    </ol>
  )
}
