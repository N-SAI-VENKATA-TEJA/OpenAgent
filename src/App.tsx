import { type FormEvent, useEffect, useMemo, useRef, useState } from 'react'
import { AIMessage, HumanMessage } from '@langchain/core/messages'
import { ChatGoogleGenerativeAI } from '@langchain/google-genai'
import { createAgent, tool } from 'langchain'
import { z } from 'zod'
import './App.css'

type IconName =
  | 'chat'
  | 'chevron'
  | 'compose'
  | 'globe'
  | 'image'
  | 'menu'
  | 'mic'
  | 'pen'
  | 'plus'
  | 'search'
  | 'voice'

type Message = {
  id: string
  role: 'user' | 'model'
  text: string
}

const GEMINI_MODEL = 'gemini-2.5-flash'
const apiKey = import.meta.env.VITE_GEMINI_API_KEY as string | undefined

const calculatorTool = tool(
  ({ expression }) => {
    const cleaned = expression.replace(/\s+/g, '')

    if (!/^[\d+\-*/().%]+$/.test(cleaned)) {
      return 'Invalid expression. Use only numbers, parentheses, and arithmetic operators.'
    }

    try {
      const result = Function(`"use strict"; return (${cleaned})`)()
      return `Result: ${String(result)}`
    } catch {
      return 'The expression could not be evaluated.'
    }
  },
  {
    name: 'calculator',
    description: 'Evaluate arithmetic expressions with +, -, *, /, %, and parentheses.',
    schema: z.object({
      expression: z.string().describe('The arithmetic expression to evaluate.'),
    }),
  },
)

const currentTimeTool = tool(
  ({ timeZone }) => {
    const date = new Date()
    const zone = timeZone || Intl.DateTimeFormat().resolvedOptions().timeZone

    return new Intl.DateTimeFormat('en-US', {
      dateStyle: 'full',
      timeStyle: 'long',
      timeZone: zone,
    }).format(date)
  },
  {
    name: 'current_time',
    description: 'Get the current date and time for a requested IANA timezone.',
    schema: z.object({
      timeZone: z.string().optional().describe('IANA timezone such as Asia/Kolkata or America/New_York.'),
    }),
  },
)

const unitConverterTool = tool(
  ({ value, from, to }) => {
    const key = `${from.toLowerCase()}_${to.toLowerCase()}`
    const conversions: Record<string, (amount: number) => number> = {
      celsius_fahrenheit: (amount) => (amount * 9) / 5 + 32,
      fahrenheit_celsius: (amount) => ((amount - 32) * 5) / 9,
      kilometers_miles: (amount) => amount * 0.621371,
      miles_kilometers: (amount) => amount / 0.621371,
      kilograms_pounds: (amount) => amount * 2.20462,
      pounds_kilograms: (amount) => amount / 2.20462,
      meters_feet: (amount) => amount * 3.28084,
      feet_meters: (amount) => amount / 3.28084,
    }

    const convert = conversions[key]

    if (!convert) {
      return `Unsupported conversion from ${from} to ${to}. Supported units: celsius, fahrenheit, kilometers, miles, kilograms, pounds, meters, feet.`
    }

    return `${value} ${from} = ${Number(convert(value).toFixed(4))} ${to}`
  },
  {
    name: 'unit_converter',
    description: 'Convert common units for temperature, distance, weight, and length.',
    schema: z.object({
      value: z.number().describe('The numeric value to convert.'),
      from: z.string().describe('The source unit.'),
      to: z.string().describe('The target unit.'),
    }),
  },
)

const notesTool = tool(
  ({ action, note }) => {
    const storageKey = 'openagent_notes'

    if (action === 'save') {
      const existing = JSON.parse(localStorage.getItem(storageKey) || '[]') as string[]
      const next = [...existing, note || '']
      localStorage.setItem(storageKey, JSON.stringify(next))
      return `Saved note ${next.length}: ${note}`
    }

    const notes = JSON.parse(localStorage.getItem(storageKey) || '[]') as string[]

    if (notes.length === 0) {
      return 'No saved notes yet.'
    }

    return notes.map((item, index) => `${index + 1}. ${item}`).join('\n')
  },
  {
    name: 'notes',
    description: 'Save or read short notes in this browser using localStorage.',
    schema: z.object({
      action: z.enum(['save', 'read']).describe('Whether to save a new note or read existing notes.'),
      note: z.string().optional().describe('The note text when action is save.'),
    }),
  },
)

const wikipediaTool = tool(
  async ({ query, language }) => {
    const wikiLanguage = language || 'en'
    const searchUrl = new URL(`https://${wikiLanguage}.wikipedia.org/w/api.php`)
    searchUrl.search = new URLSearchParams({
      action: 'query',
      format: 'json',
      list: 'search',
      origin: '*',
      srlimit: '1',
      srsearch: query,
    }).toString()

    const searchResponse = await fetch(searchUrl)

    if (!searchResponse.ok) {
      return `Wikipedia search failed with status ${searchResponse.status}.`
    }

    const searchData = (await searchResponse.json()) as {
      query?: { search?: Array<{ title: string }> }
    }
    const title = searchData.query?.search?.[0]?.title

    if (!title) {
      return `No Wikipedia article found for "${query}".`
    }

    const summaryUrl = `https://${wikiLanguage}.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`
    const summaryResponse = await fetch(summaryUrl)

    if (!summaryResponse.ok) {
      return `Found "${title}", but could not fetch the page summary.`
    }

    const summaryData = (await summaryResponse.json()) as {
      title?: string
      extract?: string
      content_urls?: { desktop?: { page?: string } }
    }
    const pageTitle = summaryData.title || title
    const extract = summaryData.extract || 'No summary available.'
    const pageUrl = summaryData.content_urls?.desktop?.page || `https://${wikiLanguage}.wikipedia.org/wiki/${encodeURIComponent(title)}`

    return `Title: ${pageTitle}\nSummary: ${extract}\nSource: ${pageUrl}`
  },
  {
    name: 'wikipedia',
    description:
      'Search Wikipedia and return a concise article summary with a source URL. Use this for encyclopedic background, people, places, concepts, history, science, and general reference questions.',
    schema: z.object({
      query: z.string().describe('The topic or article to search for on Wikipedia.'),
      language: z.string().optional().describe('Optional Wikipedia language code, default en.'),
    }),
  },
)

const agentTools = [calculatorTool, currentTimeTool, unitConverterTool, notesTool, wikipediaTool]

const navItems: Array<{ label: string; icon: IconName }> = [
  { label: 'New chat', icon: 'compose' },
  { label: 'Search chats', icon: 'search' },
  { label: 'Chats', icon: 'chat' },
]

const promptActions: Array<{ label: string; icon: IconName; prompt: string }> = [
  {
    label: 'Create an image',
    icon: 'image',
    prompt: 'Help me brainstorm a detailed image prompt.',
  },
  {
    label: 'Write or edit',
    icon: 'pen',
    prompt: 'Help me write or edit something polished.',
  },
  {
    label: 'Look something up',
    icon: 'globe',
    prompt: 'Help me research this and summarize the key points.',
  },
]

function createId() {
  return crypto.randomUUID()
}

function messageContentToText(content: unknown) {
  if (typeof content === 'string') {
    return content
  }

  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === 'string') {
          return part
        }

        if (part && typeof part === 'object' && 'text' in part && typeof part.text === 'string') {
          return part.text
        }

        return ''
      })
      .join('')
  }

  return ''
}

function Icon({ name }: { name: IconName }) {
  const common = {
    fill: 'none',
    stroke: 'currentColor',
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    strokeWidth: 1.9,
  }

  switch (name) {
    case 'chat':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4.5 11.2a7.2 7.2 0 0 1 7.6-7 7.1 7.1 0 0 1 7.4 7.1 7.2 7.2 0 0 1-7.5 7.1 8.7 8.7 0 0 1-2.6-.4l-4.1 1.6 1.2-3.7a6.8 6.8 0 0 1-2-4.7Z" {...common} />
        </svg>
      )
    case 'chevron':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="m7 9 5 5 5-5" {...common} />
        </svg>
      )
    case 'compose':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 5H6.8A2.8 2.8 0 0 0 4 7.8v9.4A2.8 2.8 0 0 0 6.8 20h9.4a2.8 2.8 0 0 0 2.8-2.8V12" {...common} />
          <path d="m11.3 12.7 7.9-7.9a1.9 1.9 0 0 1 2.7 2.7L14 15.4l-3.3.7.6-3.4Z" {...common} />
        </svg>
      )
    case 'globe':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="8.2" {...common} />
          <path d="M3.8 12h16.4M12 3.8c2.2 2.4 3.3 5.1 3.3 8.2s-1.1 5.8-3.3 8.2M12 3.8C9.8 6.2 8.7 8.9 8.7 12s1.1 5.8 3.3 8.2" {...common} />
        </svg>
      )
    case 'image':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <rect x="4" y="5" width="16" height="14" rx="2.5" {...common} />
          <circle cx="9" cy="10" r="1.7" {...common} />
          <path d="m5.8 17 4.1-4.1 2.9 2.9 2-2 3.4 3.2" {...common} />
        </svg>
      )
    case 'menu':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 7h16M4 12h16M4 17h16" {...common} />
        </svg>
      )
    case 'mic':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 14.5a3 3 0 0 0 3-3V6.8a3 3 0 1 0-6 0v4.7a3 3 0 0 0 3 3Z" {...common} />
          <path d="M6.5 11.3a5.5 5.5 0 0 0 11 0M12 17v3M9 20h6" {...common} />
        </svg>
      )
    case 'pen':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="m5 16.9-.6 3.1 3.1-.6L18.8 8.1a2.2 2.2 0 0 0-3.1-3.1L5 16.9Z" {...common} />
          <path d="m14.6 6.1 3.1 3.1" {...common} />
        </svg>
      )
    case 'plus':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 5v14M5 12h14" {...common} />
        </svg>
      )
    case 'search':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="10.7" cy="10.7" r="6.6" {...common} />
          <path d="m16 16 4.2 4.2" {...common} />
        </svg>
      )
    case 'voice':
      return (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M8 10v4M12 7v10M16 10v4M5 12v1.5M19 10.5V12" {...common} strokeWidth={2.8} />
        </svg>
      )
  }
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState('')
  const conversationRef = useRef<HTMLDivElement | null>(null)

  const agent = useMemo(() => {
    if (!apiKey) {
      return null
    }

    const model = new ChatGoogleGenerativeAI({
      apiKey,
      model: GEMINI_MODEL,
      temperature: 0.4,
    })

    return createAgent({
      model,
      tools: agentTools,
      systemPrompt:
        'You are OpenAgent, a concise and helpful AI agent. Use tools when they make an answer more accurate. You have tools for arithmetic, current date/time, unit conversion, browser-local notes, and Wikipedia lookup. Mention tool results naturally, not as raw logs, and include source URLs when a tool provides them.',
    })
  }, [])

  useEffect(() => {
    const conversation = conversationRef.current

    if (!conversation) {
      return
    }

    conversation.scrollTop = conversation.scrollHeight
  }, [messages])

  async function sendMessage(message: string) {
    const trimmed = message.trim()

    if (!trimmed || isSending) {
      return
    }

    if (!agent) {
      setError('Add VITE_GEMINI_API_KEY to .env.local, then restart the dev server.')
      return
    }

    setError('')
    setInput('')
    setIsSending(true)

    const userMessage: Message = {
      id: createId(),
      role: 'user',
      text: trimmed,
    }
    const modelMessage: Message = {
      id: createId(),
      role: 'model',
      text: '',
    }

    setMessages((current) => [...current, userMessage, modelMessage])

    try {
      const history = messages.map((item) =>
        item.role === 'user' ? new HumanMessage(item.text) : new AIMessage(item.text),
      )
      const result = await agent.invoke({
        messages: [...history, new HumanMessage(trimmed)],
      })
      const finalMessage = [...result.messages]
        .reverse()
        .find((item) => item.getType() === 'ai')
      const text = messageContentToText(finalMessage?.content)

      setMessages((current) =>
        current.map((item) =>
          item.id === modelMessage.id
            ? { ...item, text: text || 'I finished the agent run but did not receive a text response.' }
            : item,
        ),
      )
    } catch (err) {
      const errorMessage =
        err instanceof Error ? err.message : 'Something went wrong while contacting Gemini.'

      setError(errorMessage)
      setMessages((current) =>
        current.map((item) =>
          item.id === modelMessage.id
            ? {
                ...item,
                text: 'I could not reach Gemini. Check your API key and network, then try again.',
              }
            : item,
        ),
      )
    } finally {
      setIsSending(false)
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void sendMessage(input)
  }

  function startNewChat() {
    setMessages([])
    setInput('')
    setError('')
  }

  return (
    <main className="chat-app">
      <aside className="sidebar" aria-label="Chat navigation">
        <div className="mark" aria-label="OpenAI">
          <span></span>
        </div>

        <nav className="primary-nav" aria-label="Primary">
          {navItems.map((item) => (
            <button
              className="nav-row"
              type="button"
              key={item.label}
              aria-label={item.label}
              onClick={item.label === 'New chat' ? startNewChat : undefined}
            >
              <Icon name={item.icon} />
            </button>
          ))}
        </nav>

        <button className="profile-row" type="button" aria-label="Profile">
          SN
        </button>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <button className="mobile-menu" type="button" aria-label="Open menu">
            <Icon name="menu" />
          </button>
          <button className="brand-select" type="button">
            <span>ChatGPT</span>
            <Icon name="chevron" />
          </button>
          <button className="status-button" type="button" aria-label="Status">
            <span></span>
          </button>
        </header>

        <div className={messages.length === 0 ? 'empty-state' : 'chat-state'}>
          {messages.length === 0 ? (
            <h1>What&apos;s on the agenda today?</h1>
          ) : (
            <div className="conversation" aria-live="polite" ref={conversationRef}>
              {messages.map((message) => (
                <article className={`message ${message.role}`} key={message.id}>
                  <div className="message-avatar" aria-hidden="true">
                    {message.role === 'user' ? 'SN' : 'G'}
                  </div>
                  <p>{message.text || 'Thinking...'}</p>
                </article>
              ))}
            </div>
          )}

          <form className="composer" onSubmit={handleSubmit}>
            <button className="attach-button" type="button" aria-label="Attach file">
              <Icon name="plus" />
            </button>
            <label className="composer-field">
              <span className="sr-only">Message</span>
              <input
                type="text"
                placeholder="Ask anything"
                value={input}
                onChange={(event) => setInput(event.target.value)}
                disabled={isSending}
              />
            </label>
            <button className="tool-button mic" type="button" aria-label="Use microphone">
              <Icon name="mic" />
            </button>
            <button
              className="voice-button"
              type="submit"
              aria-label="Send message"
              disabled={isSending || input.trim().length === 0}
            >
              <Icon name="voice" />
            </button>
          </form>

          {error ? <p className="chat-error">{error}</p> : null}

          {messages.length === 0 ? (
            <div className="prompt-actions" aria-label="Prompt suggestions">
              {promptActions.map((action) => (
                <button
                  className="prompt-chip"
                  type="button"
                  key={action.label}
                  onClick={() => setInput(action.prompt)}
                >
                  <Icon name={action.icon} />
                  <span>{action.label}</span>
                </button>
              ))}
            </div>
          ) : null}
        </div>
      </section>
    </main>
  )
}

export default App
