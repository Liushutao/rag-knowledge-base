import { useState, useRef } from 'react'
import axios from 'axios'

interface Document {
  id: string
  filename: string
  upload_time: string
  status: string
  num_chunks: number
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: any[]
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [documents, setDocuments] = useState<Document[]>([])
  const [uploading, setUploading] = useState(false)
  const [loading, setLoading] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const API_BASE = 'http://localhost:8000/api'

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    setUploading(true)
    const formData = new FormData()
    formData.append('file', file)

    try {
      await axios.post(`${API_BASE}/documents/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      await fetchDocuments()
    } catch (err) {
      console.error('Upload failed:', err)
      alert('Upload failed. Make sure the backend is running.')
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const fetchDocuments = async () => {
    try {
      const res = await axios.get(`${API_BASE}/documents`)
      setDocuments(res.data.documents || [])
    } catch (err) {
      console.error('Failed to fetch documents:', err)
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!input.trim() || loading) return

    const userMessage: Message = { role: 'user', content: input }
    setMessages(prev => [...prev, userMessage])
    setInput('')
    setLoading(true)

    try {
      const res = await axios.post(`${API_BASE}/chat`, {
        question: input,
        top_k: 5
      })

      const assistantMessage: Message = {
        role: 'assistant',
        content: res.data.answer,
        sources: res.data.sources
      }
      setMessages(prev => [...prev, assistantMessage])
    } catch (err) {
      console.error('Chat failed:', err)
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: 'Sorry, I encountered an error. Make sure the backend is running and you have uploaded documents.'
      }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-600 to-blue-700 p-4">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="bg-white rounded-xl shadow-xl p-6 mb-4">
          <h1 className="text-2xl font-bold text-gray-800">📚 RAG Knowledge Base Q&A</h1>
          <p className="text-gray-600">Upload documents and ask questions powered by AI</p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Document Upload Panel */}
          <div className="bg-white rounded-xl shadow-xl p-6">
            <h2 className="text-lg font-semibold mb-4">📁 Documents</h2>
            
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md,.docx"
              onChange={handleUpload}
              disabled={uploading}
              className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-semibold file:bg-purple-50 file:text-purple-700 hover:file:bg-purple-100 disabled:opacity-50"
            />
            
            {uploading && <p className="mt-2 text-sm text-purple-600">Uploading...</p>}

            <div className="mt-4 space-y-2">
              {documents.length === 0 ? (
                <p className="text-sm text-gray-500">No documents uploaded yet</p>
              ) : (
                documents.map(doc => (
                  <div key={doc.id} className="p-3 bg-gray-50 rounded-lg text-sm">
                    <p className="font-medium text-gray-700 truncate">{doc.filename}</p>
                    <p className="text-gray-500">{doc.num_chunks} chunks • {doc.status}</p>
                  </div>
                ))
              )}
            </div>
            
            <button
              onClick={fetchDocuments}
              className="mt-4 w-full py-2 px-4 bg-gray-100 hover:bg-gray-200 rounded-lg text-sm transition"
            >
              Refresh
            </button>
          </div>

          {/* Chat Panel */}
          <div className="lg:col-span-2 bg-white rounded-xl shadow-xl p-6 flex flex-col" style={{ height: '600px' }}>
            <h2 className="text-lg font-semibold mb-4">💬 Chat</h2>
            
            <div className="flex-1 overflow-y-auto space-y-4 mb-4">
              {messages.length === 0 && (
                <div className="text-center text-gray-500 mt-20">
                  <p className="text-4xl mb-2">🤖</p>
                  <p>Upload documents and start asking questions!</p>
                </div>
              )}
              
              {messages.map((msg, idx) => (
                <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div className={`max-w-[80%] p-4 rounded-xl ${
                    msg.role === 'user' 
                      ? 'bg-purple-600 text-white' 
                      : 'bg-gray-100 text-gray-800'
                  }`}>
                    <p className="whitespace-pre-wrap">{msg.content}</p>
                    
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="mt-3 pt-3 border-t border-gray-300">
                        <p className="text-xs opacity-75 mb-2">Sources:</p>
                        {msg.sources.map((s, i) => (
                          <div key={i} className="text-xs opacity-75 mb-1">
                            [{i + 1}] {s.metadata?.filename || 'Unknown'} (relevance: {(s.relevance_score * 100).toFixed(0)}%)
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))}
              
              {loading && (
                <div className="flex justify-start">
                  <div className="bg-gray-100 p-4 rounded-xl">
                    <p className="text-gray-500">Thinking...</p>
                  </div>
                </div>
              )}
            </div>

            <form onSubmit={handleSubmit} className="flex gap-2">
              <input
                type="text"
                value={input}
                onChange={e => setInput(e.target.value)}
                placeholder="Ask a question about your documents..."
                disabled={loading}
                className="flex-1 px-4 py-3 border border-gray-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-purple-500 disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={loading || !input.trim()}
                className="px-6 py-3 bg-purple-600 text-white rounded-xl hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed transition font-medium"
              >
                Send
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
