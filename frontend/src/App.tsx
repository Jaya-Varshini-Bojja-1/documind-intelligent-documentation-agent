import { useEffect, useState } from 'react'
import { api, type Collection } from './api'
import { ChatPanel } from './components/ChatPanel'
import { DocumentPanel } from './components/DocumentPanel'

type Tab = 'chat' | 'documents'

export default function App() {
  const [collection, setCollection] = useState<Collection | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('chat')
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    api
      .defaultCollection()
      .then(setCollection)
      .catch((err: Error) => setLoadError(err.message))
  }, [])

  const tabClass = (active: boolean) =>
    `rounded px-4 py-2 text-sm ${active ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'}`

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 px-6 py-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">DocuMind</h1>
          <p className="text-sm text-slate-400">Answers grounded in your documents</p>
        </div>
        <nav className="flex gap-2">
          <button type="button" className={tabClass(tab === 'chat')} onClick={() => setTab('chat')}>
            Chat
          </button>
          <button
            type="button"
            className={tabClass(tab === 'documents')}
            onClick={() => setTab('documents')}
          >
            Documents
          </button>
        </nav>
      </header>

      {loadError && (
        <p className="m-6 rounded border border-red-800 bg-red-950 p-4 text-sm text-red-200">
          Could not reach the API: {loadError}. Is the backend running on port 8000?
        </p>
      )}

      {collection && tab === 'chat' && (
        <div className="p-6">
          <ChatPanel collectionId={collection.id} />
        </div>
      )}

      {collection && tab === 'documents' && (
        <div className="mx-auto max-w-2xl p-6">
          <DocumentPanel
            collection={collection}
            refreshKey={refreshKey}
            onChanged={() => setRefreshKey((key) => key + 1)}
          />
        </div>
      )}
    </main>
  )
}
