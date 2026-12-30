import type { AskResult, AskStatus, Citation } from '../api'

const STATUS_LABEL: Record<AskStatus, string> = {
  answered: 'Answered',
  partial: 'Partially answered',
  clarification_required: 'Needs clarification',
  abstained: 'Not in the documents',
}

const STATUS_STYLE: Record<AskStatus, string> = {
  answered: 'bg-emerald-900 text-emerald-200',
  partial: 'bg-amber-900 text-amber-200',
  clarification_required: 'bg-sky-900 text-sky-200',
  abstained: 'bg-slate-800 text-slate-300',
}

const REASON_TEXT: Record<string, string> = {
  insufficient_evidence: 'The documents do not contain enough evidence for this question.',
  unusable_evidence: 'The retrieved passages were not relevant enough to answer.',
  no_evidence: 'No matching passages were found in the documents.',
  out_of_scope: 'This question is outside the scope of the documents.',
  unsafe_question: 'This question cannot be answered.',
}

function location(citation: Citation): string {
  const parts: string[] = [citation.filename]
  if (citation.heading_path) parts.push(citation.heading_path)
  if (citation.page_number) parts.push(`page ${citation.page_number}`)
  if (citation.openapi_method && citation.openapi_path) {
    parts.push(`${citation.openapi_method.toUpperCase()} ${citation.openapi_path}`)
  }
  return parts.join(' · ')
}

export function AnswerView({ result }: { result: AskResult }) {
  const citationById = new Map(result.citations.map((c) => [c.citation_id, c]))
  const reason = result.abstention_reason
    ? REASON_TEXT[result.abstention_reason] ?? result.abstention_reason
    : null

  return (
    <article className="space-y-4 rounded-lg border border-slate-800 bg-slate-900 p-5">
      <div className="flex flex-wrap items-center gap-3">
        <span className={`rounded px-2 py-1 text-xs ${STATUS_STYLE[result.status]}`}>
          {STATUS_LABEL[result.status]}
        </span>
        <span className="text-xs text-slate-500">
          {result.trace.retrieval_attempts} search · {result.trace.repair_attempts} repair
        </span>
      </div>

      {result.status === 'clarification_required' && (
        <p className="text-sm text-slate-200">{result.clarification_question}</p>
      )}

      {result.status === 'abstained' && reason && (
        <p className="text-sm text-slate-300">{reason}</p>
      )}

      {result.claims.length > 0 && (
        <ul className="space-y-3">
          {result.claims.map((claim) => (
            <li key={claim.claim_id} className="text-sm leading-relaxed">
              {claim.text}{' '}
              {claim.citation_ids.map((id) => (
                <sup key={id} className="ml-0.5 text-sky-400">
                  [{id}]
                </sup>
              ))}
            </li>
          ))}
        </ul>
      )}

      {result.citations.length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
            Sources
          </h3>
          <ul className="space-y-3">
            {result.citations.map((citation) => (
              <li key={citation.citation_id} className="rounded bg-slate-950 p-3">
                <p className="text-xs text-sky-300">
                  [{citation.citation_id}] {location(citation)}
                </p>
                {citation.excerpt && (
                  <p className="mt-2 line-clamp-4 whitespace-pre-wrap text-xs text-slate-400">
                    {citation.excerpt}
                  </p>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {citationById.size === 0 && result.status === 'answered' && (
        <p className="text-xs text-slate-500">No sources were attached to this answer.</p>
      )}

      <details className="text-xs text-slate-400">
        <summary className="cursor-pointer hover:text-slate-200">
          Agent trace ({result.trace.events.length} steps)
        </summary>
        <ol className="mt-2 space-y-1 font-mono">
          {result.trace.events.map((event) => (
            <li key={event.seq}>
              {event.seq}. {event.node} · {event.status}
              {event.decision ? ` → ${event.decision}` : ''} · {event.duration_ms} ms
            </li>
          ))}
        </ol>
      </details>
    </article>
  )
}
