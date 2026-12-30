import { useEffect, useState } from 'react'
import { api, type Collection, type DocumentSummary } from '../api'

type Props = {
  collection: Collection
  refreshKey: number
  onChanged: () => void
}

const STATUS_STYLE: Record<DocumentSummary['status'], string> = {
  pending: 'bg-amber-900 text-amber-200',
  ready: 'bg-emerald-900 text-emerald-200',
  failed: 'bg-red-900 text-red-200',
}

export function DocumentPanel({ collection, refreshKey, onChanged }: Props) {
  const [documents, setDocuments] = useState<DocumentSummary[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .listDocuments(collection.id)
      .then(setDocuments)
      .catch((err: Error) => setError(err.message))
  }, [collection.id, refreshKey])

  async function upload(file: File) {
    setBusy(true)
    setError(null)
    try {
      await api.uploadDocument(collection.id, file)
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed')
    } finally {
      setBusy(false)
    }
  }

  async function remove(document: DocumentSummary) {
    setError(null)
    try {
      await api.deleteDocument(collection.id, document.id)
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed')
    }
  }

  return (
    <section className="rounded-lg border border-slate-800 bg-slate-900 p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">
        Documents
      </h2>
      <p className="mt-1 text-xs text-slate-500">
        .md, .txt, .pdf, .yaml, .yml or .json (OpenAPI). Up to 10 MB.
      </p>

      <label className="mt-4 block cursor-pointer rounded border border-dashed border-slate-600 p-4 text-center text-sm text-slate-300 hover:border-sky-500">
        {busy ? 'Uploading and indexing…' : 'Choose a file to upload'}
        <input
          type="file"
          className="hidden"
          disabled={busy}
          accept=".md,.txt,.pdf,.yaml,.yml,.json"
          onChange={(event) => {
            const file = event.target.files?.[0]
            event.target.value = ''
            if (file) void upload(file)
          }}
        />
      </label>

      {error && <p className="mt-3 text-sm text-red-300">{error}</p>}

      <ul className="mt-4 space-y-2">
        {documents.length === 0 && (
          <li className="text-sm text-slate-500">No documents yet.</li>
        )}
        {documents.map((document) => (
          <li
            key={document.id}
            className="flex items-start justify-between gap-2 rounded bg-slate-950 p-3"
          >
            <div className="min-w-0">
              <p className="truncate text-sm">{document.filename}</p>
              <span
                className={`mt-1 inline-block rounded px-2 py-0.5 text-xs ${STATUS_STYLE[document.status]}`}
              >
                {document.status}
              </span>
              {document.error_message && (
                <p className="mt-1 text-xs text-red-300">{document.error_message}</p>
              )}
            </div>
            <button
              type="button"
              onClick={() => void remove(document)}
              className="shrink-0 text-xs text-slate-400 hover:text-red-300"
            >
              Remove
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
