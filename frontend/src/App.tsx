import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'

type Role = 'learner' | 'faculty' | 'admin'
type Mod1Tab = 'text' | 'audio' | 'video' | 'plot'

interface UserProfile {
  user_id: string
  email: string
  full_name: string
  role: Role
}

interface AuthSession {
  accessToken: string
  refreshToken: string
  user: UserProfile
}

interface CitationRef {
  source_id: string
  title?: string | null
  snippet?: string | null
  score?: number | null
}

interface MCQItem {
  question: string
  options: string[]
  answer_index: number
  explanation?: string | null
}

interface Mod1Response {
  request_id: string
  modality: Mod1Tab
  response_source?: 'scikit_learn' | 'huggingface_whisper' | 'baseline'
  result: {
    explanation?: string
    formula?: string | null
    worked_steps?: string[]
    transcript?: string | null
    gaps?: string[]
    summary?: string
    mcqs?: MCQItem[]
    diagnosis?: string
    evidence?: string[]
    suggestions?: string[]
    severity?: string | null
    confidence?: number | null
    citations?: CitationRef[]
  }
}

interface RagAnswerResponse {
  question: string
  answer: string
  grounded: boolean
  abstained: boolean
  abstention_reason?: string | null
  provider: string
  citations: CitationRef[]
  chunks: CitationRef[]
}

interface ProgressEvent {
  event_id: string
  module: string
  topic: string
  score: number | null
  completed: boolean
  created_at: string
}

interface ProgressSummary {
  user_id: string
  total_events: number
  completed_events: number
  modules_practiced: string[]
  topics_mastered: string[]
  average_score: number | null
  events: ProgressEvent[]
}

const DEMO_ACCOUNTS: Record<Role, { label: string; email: string; password: string }> = {
  learner: { label: 'Learner', email: 'learner@mltutor.edu', password: 'LearnerDemo!2026' },
  faculty: { label: 'Faculty', email: 'faculty@mltutor.edu', password: 'FacultyDemo!2026' },
  admin: { label: 'Admin', email: 'admin@mltutor.edu', password: 'AdminDemo!2026' },
}

const MODULES = [
  {
    id: 1,
    title: 'Multimodal AI Tutor',
    subtitle: 'Text, audio, video, and loss-curve / confusion-matrix diagnosis.',
    icon: '✦',
    tag: 'MULTIMODAL AI',
  },
  {
    id: 2,
    title: 'Transformer Models',
    subtitle: 'Encoder-only, decoder-only, and encoder-decoder architectures.',
    icon: '◈',
    tag: 'DEEP LEARNING',
  },
  {
    id: 3,
    title: 'RAG Knowledge Tutor',
    subtitle: 'Top-5 grounded retrieval with source citations and abstentions.',
    icon: '⌘',
    tag: 'RETRIEVAL AI',
  },
  {
    id: 4,
    title: 'Fine-tuned AI Tutor',
    subtitle: 'Faculty/admin offline QLoRA fine-tuning and 24-case evaluation.',
    icon: '◎',
    tag: 'FACULTY / ADMIN',
  },
]

const SESSION_KEY = 'ml_tutor_session_v1'

function loadStoredSession(): AuthSession | null {
  try {
    const raw = window.localStorage.getItem(SESSION_KEY)
    return raw ? (JSON.parse(raw) as AuthSession) : null
  } catch {
    return null
  }
}

function App() {
  const [session, setSession] = useState<AuthSession | null>(() => loadStoredSession())
  const [rolePreset, setRolePreset] = useState<Role>('learner')
  const [email, setEmail] = useState(DEMO_ACCOUNTS.learner.email)
  const [password, setPassword] = useState(DEMO_ACCOUNTS.learner.password)
  const [authError, setAuthError] = useState('')
  const [authLoading, setAuthLoading] = useState(false)

  const [selectedModule, setSelectedModule] = useState<number | null>(null)
  const [progress, setProgress] = useState<ProgressSummary | null>(null)
  const [activityOpen, setActivityOpen] = useState(false)
  const [learnerId, setLearnerId] = useState('usr-learner-001')
  const [learnerProgress, setLearnerProgress] = useState<ProgressSummary | null>(null)
  const [learnerProgressError, setLearnerProgressError] = useState('')
  const [apiError, setApiError] = useState('')
  const [busy, setBusy] = useState(false)

  // Mod 1 state
  const [mod1Tab, setMod1Tab] = useState<Mod1Tab>('text')
  const [textQuery, setTextQuery] = useState('My model has 99% training accuracy, does more epochs fix overfitting?')
  const [audioUri, setAudioUri] = useState('s3://ml-tutor/uploads/explanation.wav')
  const [audioTranscript, setAudioTranscript] = useState('More epochs always prevents overfitting right?')
  const [videoUri, setVideoUri] = useState('s3://ml-tutor/lectures/backprop.mp4')
  const [videoTopic, setVideoTopic] = useState('Backpropagation and vanishing gradients')
  const [plotType, setPlotType] = useState<'loss_curve' | 'confusion_matrix'>('loss_curve')
  const [trainLoss, setTrainLoss] = useState('0.14')
  const [valLoss, setValLoss] = useState('0.72')
  const [tp, setTp] = useState('2')
  const [fp, setFp] = useState('4')
  const [fn, setFn] = useState('8')
  const [tn, setTn] = useState('986')
  const [plotImagePreview, setPlotImagePreview] = useState('')
  const [plotImageName, setPlotImageName] = useState('')
  const [architectureTab, setArchitectureTab] = useState<'encoder' | 'decoder' | 'seq2seq'>('encoder')
  const [mod2Report, setMod2Report] = useState<Record<string, unknown> | null>(null)
  const [mod2ReportError, setMod2ReportError] = useState('')
  const [mod4Report, setMod4Report] = useState<Record<string, unknown> | null>(null)
  const [mod4ReportError, setMod4ReportError] = useState('')


  const [mod1Result, setMod1Result] = useState<Mod1Response | null>(null)

  // Mod 3 state
  const [ragQuestion, setRagQuestion] = useState('What is the bias-variance tradeoff?')
  const [ragResult, setRagResult] = useState<RagAnswerResponse | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)

  // Mod 4 status
  const [mod4Status, setMod4Status] = useState<string>('')

  const saveSession = useCallback((next: AuthSession | null) => {
    setSession(next)
    try {
      if (next) window.localStorage.setItem(SESSION_KEY, JSON.stringify(next))
      else window.localStorage.removeItem(SESSION_KEY)
    } catch {
      // ignore storage quota failures
    }
  }, [])

  const apiFetch = useCallback(
    async (path: string, init: RequestInit = {}): Promise<Response> => {
      const active = session
      const headers = new Headers(init.headers)
      if (!headers.has('Content-Type') && init.body) {
        headers.set('Content-Type', 'application/json')
      }
      if (active?.accessToken) {
        headers.set('Authorization', `Bearer ${active.accessToken}`)
      }

      let resp = await fetch(path, { ...init, headers })

      if (resp.status === 401 && active?.refreshToken) {
        const refreshResp = await fetch('/auth/refresh', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ refresh_token: active.refreshToken }),
        })
        if (refreshResp.ok) {
          const data = await refreshResp.json()
          const refreshed: AuthSession = {
            accessToken: data.access_token,
            refreshToken: data.refresh_token,
            user: data.user,
          }
          saveSession(refreshed)
          headers.set('Authorization', `Bearer ${refreshed.accessToken}`)
          resp = await fetch(path, { ...init, headers })
        } else {
          saveSession(null)
        }
      }
      return resp
    },
    [session, saveSession],
  )

  const refreshProgress = useCallback(async () => {
    if (!session) return
    try {
      const resp = await apiFetch('/api/progress/me')
      if (resp.ok) setProgress((await resp.json()) as ProgressSummary)
    } catch {
      // ignore transient progress load errors
    }
  }, [session, apiFetch])

  useEffect(() => {
    if (!session) return
    let cancelled = false
    async function loadInitialProgress() {
      try {
        const resp = await apiFetch('/api/progress/me')
        if (resp.ok && !cancelled) {
          setProgress((await resp.json()) as ProgressSummary)
        }
      } catch {
        // ignore transient progress load errors
      }
    }
    void loadInitialProgress()
    return () => {
      cancelled = true
    }
  }, [session, apiFetch])

  async function recordProgress(moduleName: 'mod1' | 'mod2' | 'mod3' | 'mod4', topic: string) {
    try {
      await apiFetch('/api/progress/events', {
        method: 'POST',
        body: JSON.stringify({ module: moduleName, topic, activity: 'workspace_query', score: 0.85, completed: true }),
      })
      void refreshProgress()
    } catch {
      // non-blocking
    }
  }

  async function loadMod2Report(file: File) {
    setMod2ReportError('')
    setMod2Report(null)

    try {
      const parsed: unknown = JSON.parse(await file.text())

      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('JSON must contain an object.')
      }

      const report = parsed as Record<string, unknown>
      const hasHistory = Array.isArray(report.history)
      const hasSampling = Array.isArray(report.sampling)
      const hasConfusionMatrix = Array.isArray(report.confusion_matrix)

      if (!hasHistory && !hasSampling && !hasConfusionMatrix) {
        throw new Error('No supported history, sampling, or confusion_matrix data found.')
      }

      setMod2Report(report)
    } catch (error) {
      setMod2ReportError(
        error instanceof Error ? error.message : 'Unable to read JSON report.'
      )
    }
  }

  async function loadMod4Report(file: File) {
    setMod4ReportError('')
    setMod4Report(null)

    try {
      const parsed: unknown = JSON.parse(await file.text())

      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('Invalid comparison report JSON.')
      }

      const report = parsed as Record<string, unknown>

      if (
        !report.summary ||
        typeof report.summary !== 'object' ||
        Array.isArray(report.summary) ||
        !Array.isArray(report.comparisons)
      ) {
        throw new Error('Expected summary and comparisons fields from eval_compare.py.')
      }

      setMod4Report(report)
    } catch (error) {
      setMod4ReportError(
        error instanceof Error ? error.message : 'Unable to read comparison report.'
      )
    }
  }

  function applyDemoRole(role: Role) {
    setRolePreset(role)
    setEmail(DEMO_ACCOUNTS[role].email)
    setPassword(DEMO_ACCOUNTS[role].password)
    setAuthError('')
  }

  async function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!email || !password) {
      setAuthError('Please enter your email and password.')
      return
    }
    setAuthError('')
    setAuthLoading(true)
    try {
      const resp = await fetch('/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      })
      const body = await resp.json()
      if (!resp.ok) {
        setAuthError(`HTTP ${resp.status}: ${body.detail || body.error || 'Login failed.'}`)
        return
      }
      saveSession({
        accessToken: body.access_token,
        refreshToken: body.refresh_token,
        user: body.user,
      })
      setSelectedModule(null)
      setMod1Result(null)
      setRagResult(null)
      setMod4Status('')
    } catch {
      setAuthError('Unable to reach gateway /auth/login. Is the backend running?')
    } finally {
      setAuthLoading(false)
    }
  }

  async function handleLogout() {
    if (session?.refreshToken) {
      try {
        await fetch('/auth/logout', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ refresh_token: session.refreshToken }),
        })
      } catch {
        // ignore network errors on logout
      }
    }
    saveSession(null)
    setSelectedModule(null)
    setProgress(null)
    setApiError('')
  }

  async function runMod1Diagnosis(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setApiError('')
    setMod1Result(null)
    try {
      let bodyPayload: Record<string, unknown> = {}
      if (mod1Tab === 'text') {
        bodyPayload = { query: textQuery }
      } else if (mod1Tab === 'audio') {
        bodyPayload = { audio_uri: audioUri, transcript: audioTranscript || undefined }
      } else if (mod1Tab === 'video') {
        bodyPayload = { video_uri: videoUri, topic_hint: videoTopic }
      } else {
        bodyPayload =
          plotType === 'loss_curve'
            ? {
                image_uri: 's3://ml-tutor/plots/loss_curve.png',
                plot_type_hint: 'loss_curve',
                metrics_context: { train_loss: Number(trainLoss), val_loss: Number(valLoss) },
              }
            : {
                image_uri: 's3://ml-tutor/plots/confusion_matrix.png',
                plot_type_hint: 'confusion_matrix',
                metrics_context: { tp: Number(tp), fp: Number(fp), fn: Number(fn), tn: Number(tn) },
              }
      }

      const resp = await apiFetch(`/api/mod1/diagnose/${mod1Tab}`, {
        method: 'POST',
        body: JSON.stringify(bodyPayload),
      })
      const data = await resp.json()
      if (!resp.ok) {
        setApiError(`HTTP ${resp.status}: ${JSON.stringify(data)}`)
        return
      }
      setMod1Result(data as Mod1Response)
      void recordProgress('mod1', `${mod1Tab}_diagnosis`)
    } catch {
      setApiError('Request to /api/mod1 failed.')
    } finally {
      setBusy(false)
    }
  }

  async function testMod1Validation() {
    setBusy(true)
    setApiError('')
    setMod1Result(null)
    try {
      const resp = await apiFetch('/api/mod1/diagnose/text', {
        method: 'POST',
        body: JSON.stringify({}),
      })
      const data = await resp.json()
      setApiError(`Validation demo — HTTP ${resp.status}: ${JSON.stringify(data)}`)
    } catch {
      setApiError('Unable to run validation demo.')
    } finally {
      setBusy(false)
    }
  }

  async function runRagAnswer(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setApiError('')
    try {
      const resp = await apiFetch('/api/mod3/answer', {
        method: 'POST',
        body: JSON.stringify({ question: ragQuestion, top_k: 5 }),
      })
      const data = await resp.json()
      if (!resp.ok) {
        setApiError(`HTTP ${resp.status}: ${JSON.stringify(data)}`)
        return
      }
      setRagResult(data as RagAnswerResponse)
      setDrawerOpen(true)
      void recordProgress('mod3', 'rag_qa')
    } catch {
      setApiError('Request to /api/mod3/answer failed.')
    } finally {
      setBusy(false)
    }
  }

  async function fetchLearnerProgress() {
    if (!learnerId.trim()) {
      setLearnerProgressError('Enter a learner ID.')
      return
    }

    setLearnerProgressError('')
    setLearnerProgress(null)
    setBusy(true)

    try {
      const resp = await apiFetch(
        `/api/progress/learners/${encodeURIComponent(learnerId.trim())}`
      )
      const data = await resp.json()

      if (!resp.ok) {
        setLearnerProgressError(
          resp.status === 403
            ? 'Access denied: faculty/admin role required.'
            : `HTTP ${resp.status}: ${data.detail || 'Unable to load learner progress.'}`
        )
        return
      }

      setLearnerProgress(data as ProgressSummary)
    } catch {
      setLearnerProgressError('Unable to fetch learner progress.')
    } finally {
      setBusy(false)
    }
  }

  async function checkMod4Access() {
    setBusy(true)
    setApiError('')
    try {
      const resp = await apiFetch('/api/mod4/health')
      const data = await resp.json()
      if (!resp.ok) {
        setMod4Status(`HTTP ${resp.status}: ${data.detail || 'Forbidden'}`)
      } else {
        setMod4Status(`HTTP 200 OK — ${data.service} v${data.version} (faculty/admin access granted)`)
      }
    } catch {
      setApiError('Request to /api/mod4/health failed.')
    } finally {
      setBusy(false)
    }
  }

  if (session) {
    const activeModule = MODULES.find((m) => m.id === selectedModule)
    const displayRole = session.user.role.toUpperCase()

    return (
      <main className="dashboard">
        <aside className="dashboard-sidebar">
          <div className="dashboard-brand">
            <div className="mini-logo">ML</div>
            <span>ML / TUTOR</span>
          </div>

          <div className="sidebar-label">WORKSPACE</div>
          <button
            className={`sidebar-link ${selectedModule === null ? 'active' : ''}`}
            onClick={() => { setSelectedModule(null); setApiError('') }}
          >
            <span>⌂</span> Dashboard
          </button>

          <div className="sidebar-label">LEARNING</div>
          {MODULES.map((m) => (
            <button
              key={m.id}
              className={`sidebar-link ${selectedModule === m.id ? 'active' : ''}`}
              onClick={() => { setSelectedModule(m.id); setApiError('') }}
            >
              <span>{m.icon}</span> Module {m.id}
            </button>
          ))}

          <div className="sidebar-user">
            <div className="avatar">{displayRole[0]}</div>
            <div>
              <strong>{displayRole}</strong>
              <small>{session.user.email}</small>
            </div>
          </div>
        </aside>

        <section className="dashboard-main">
          <header className="dashboard-header">
            <div>
              <span className="dashboard-kicker">ML CONCEPT TUTOR / SDP #42</span>
              <p>Signed in as {session.user.full_name} ({session.user.role}) ✦</p>
            </div>
            <button className="logout-button" onClick={() => void handleLogout()}>Log out ↗</button>
          </header>

          {apiError && <div className="api-error-banner">{apiError}</div>}

          {activeModule?.id === 1 && (
            <div className="module-detail tutor-panel">
              <button className="back-button" onClick={() => setSelectedModule(null)}>← Back to dashboard</button>
              <span className="dashboard-kicker">MODULE 01 / MULTIMODAL</span>
              <h1>Multimodal Concept &amp; Plot Tutor</h1>
              <div className="tab-row">
                {(['text', 'audio', 'video', 'plot'] as Mod1Tab[]).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    className={`tab-btn ${mod1Tab === tab ? 'active' : ''}`}
                    onClick={() => { setMod1Tab(tab); setMod1Result(null); setApiError('') }}
                  >
                    {tab.toUpperCase()}
                  </button>
                ))}
              </div>

              <form onSubmit={(e) => void runMod1Diagnosis(e)} className="tutor-form">
                {mod1Tab === 'text' && (
                  <textarea id="mod1-text-query" name="textQuery" aria-label="ML concept question" value={textQuery} onChange={(e) => setTextQuery(e.target.value)} rows={3} placeholder="Ask an ML concept question..." />
                )}
                {mod1Tab === 'audio' && (
                  <>
                    <input id="mod1-audio-uri" name="audioUri" aria-label="Audio URI" value={audioUri} onChange={(e) => setAudioUri(e.target.value)} placeholder="Audio URI" />
                    <textarea id="mod1-audio-transcript" name="audioTranscript" aria-label="Audio transcript" value={audioTranscript} onChange={(e) => setAudioTranscript(e.target.value)} rows={2} placeholder="Optional pre-transcribed explanation" />
                  </>
                )}
                {mod1Tab === 'video' && (
                  <>
                    <input id="mod1-video-uri" name="videoUri" aria-label="Video URI" value={videoUri} onChange={(e) => setVideoUri(e.target.value)} placeholder="Video URI" />
                    <input id="mod1-video-topic" name="videoTopic" aria-label="Lecture topic hint" value={videoTopic} onChange={(e) => setVideoTopic(e.target.value)} placeholder="Lecture topic hint" />
                  </>
                )}
                {mod1Tab === 'plot' && (
                  <>
                    <div className="plot-upload-zone">
                      <label htmlFor="plot-image-input">
                        Select or drop a PNG/JPG plot image
                      </label>
                      <input
                        id="plot-image-input"
                        type="file"
                        accept="image/png,image/jpeg"
                        onChange={(e) => {
                          const file = e.target.files?.[0]
                          if (!file) return
                          if (!['image/png', 'image/jpeg'].includes(file.type)) {
                            setApiError('Select a PNG or JPG image.')
                            return
                          }
                          setApiError('')
                          setPlotImageName(file.name)
                          const reader = new FileReader()
                          reader.onload = () => setPlotImagePreview(String(reader.result))
                          reader.readAsDataURL(file)
                        }}
                      />
                      {plotImagePreview && (
                        <div className="plot-preview">
                          <p>{plotImageName}</p>
                          <img src={plotImagePreview} alt="Plot preview" />
                          <button type="button" onClick={() => {
                            setPlotImagePreview('')
                            setPlotImageName('')
                          }}>Remove image</button>
                        </div>
                      )}
                    </div>

                  
                    <select id="mod1-plot-type" name="plotType" aria-label="Plot type" value={plotType} onChange={(e) => setPlotType(e.target.value as 'loss_curve' | 'confusion_matrix')}>
                      <option value="loss_curve">Loss Curve (train_loss / val_loss)</option>
                      <option value="confusion_matrix">Confusion Matrix (TP / FP / FN / TN)</option>
                    </select>
                    {plotType === 'loss_curve' ? (
                      <div className="grid-2">
                        <input id="mod1-train-loss" name="trainLoss" aria-label="Training loss" value={trainLoss} onChange={(e) => setTrainLoss(e.target.value)} placeholder="train_loss" />
                        <input id="mod1-val-loss" name="valLoss" aria-label="Validation loss" value={valLoss} onChange={(e) => setValLoss(e.target.value)} placeholder="val_loss" />
                      </div>
                    ) : (
                      <div className="grid-2">
                        <input id="mod1-tp" name="tp" aria-label="True positives" value={tp} onChange={(e) => setTp(e.target.value)} placeholder="TP" />
                        <input id="mod1-fp" name="fp" aria-label="False positives" value={fp} onChange={(e) => setFp(e.target.value)} placeholder="FP" />
                        <input id="mod1-fn" name="fn" aria-label="False negatives" value={fn} onChange={(e) => setFn(e.target.value)} placeholder="FN" />
                        <input id="mod1-tn" name="tn" aria-label="True negatives" value={tn} onChange={(e) => setTn(e.target.value)} placeholder="TN" />
                      </div>
                    )}
                  </>
                )}
                <button className="login-button" type="submit" disabled={busy}>
                  {busy ? 'Diagnosing...' : `Run /diagnose/${mod1Tab}`}
                </button>
                <button
                  className="secondary-button"
                  type="button"
                  disabled={busy}
                  onClick={() => void testMod1Validation()}
                >
                  Test 422 Validation
                </button>
              </form>

              {mod1Result && (
                <div className="result-card">
                  <div className="result-card-head">
                    <span className="dashboard-kicker">RESPONSE / {mod1Result.request_id}</span>
                    <div className="meta-badges">
                      {mod1Result.result.severity && (
                        <span className={`meta-badge severity-${mod1Result.result.severity.toLowerCase()}`}>
                          Severity: {mod1Result.result.severity.toUpperCase()}
                        </span>
                      )}
                      {mod1Result.result.confidence != null && (
                        <span className="meta-badge">
                          Confidence: {(mod1Result.result.confidence * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>
                  </div>
                  {mod1Result.modality === 'text' && (
                    <>
                      <p><strong>Explanation:</strong> {mod1Result.result.explanation}</p>
                      {mod1Result.result.formula && <pre className="formula-box">{mod1Result.result.formula}</pre>}
                      <strong>Worked Steps:</strong>
                      <ol>{mod1Result.result.worked_steps?.map((s, i) => <li key={i}>{s.replace(/^\d+\.\s*/, '')}</li>)}</ol>
                    </>
                  )}
                  {mod1Result.modality === 'audio' && (
                    <>
                      <p><strong>Transcript:</strong> {mod1Result.result.transcript}</p>
                      <strong>Gaps:</strong>
                      <ul>{mod1Result.result.gaps?.map((g, i) => <li key={i}>{g}</li>)}</ul>
                    </>
                  )}
                  {mod1Result.modality === 'video' && (
                    <>
                      <p><strong>Summary:</strong> {mod1Result.result.summary}</p>
                      <strong>MCQs:</strong>
                      {mod1Result.result.mcqs?.map((mcq, i) => (
                        <div key={i} className="mcq-item">
                          <p><strong>Q{i + 1}:</strong> {mcq.question}</p>
                          <ul>{mcq.options.map((opt, oi) => <li key={oi}>{oi === mcq.answer_index ? '✅ ' : ''}{opt}</li>)}</ul>
                        </div>
                      ))}
                    </>
                  )}
                  {mod1Result.modality === 'plot' && (
                    <>
                      <p><strong>Diagnosis:</strong> {mod1Result.result.diagnosis}</p>
                      <strong>Evidence:</strong>
                      <ul>{mod1Result.result.evidence?.map((ev, i) => <li key={i}>{ev}</li>)}</ul>
                      <strong>Suggestions:</strong>
                      <ul>{mod1Result.result.suggestions?.map((sg, i) => <li key={i}>{sg}</li>)}</ul>
                    </>
                  )}
                  <div className={`response-source-banner source-${mod1Result.response_source || 'scikit_learn'}`}>
                    <strong>
                      {mod1Result.response_source === 'huggingface_whisper'
                        ? 'Offline Hugging Face Whisper + scikit-learn'
                        : mod1Result.response_source === 'baseline'
                          ? 'Offline worked-math baseline'
                          : 'Offline scikit-learn diagnosis'}
                    </strong>
                  </div>
                  {(mod1Result.result.citations?.length ?? 0) > 0 && (
                    <div className="mod1-citations">
                      <strong>Sources &amp; Citations:</strong>
                      {mod1Result.result.citations?.map((c, i) => (
                        <div key={`${c.source_id}-${i}`} className="citation-item">
                          <strong>[{i + 1}] {c.title || c.source_id}</strong>
                          <small>{c.source_id}{c.score != null ? ` • score ${c.score.toFixed(3)}` : ''}</small>
                          {c.snippet && <p>{c.snippet}</p>}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {activeModule?.id === 2 && (
            <div className="module-detail tutor-panel">
              <button className="back-button" onClick={() => setSelectedModule(null)}>← Back to dashboard</button>
              <span className="dashboard-kicker">MODULE 02 / TRANSFORMERS</span>
              <h1>Custom Transformer Families</h1>
              <div className="result-card mod2-architecture">
                <h2>Explore Transformer Architectures</h2>
                <div className="tab-row">
                  <button type="button" className={architectureTab === 'encoder' ? 'tab-btn active' : 'tab-btn'} onClick={() => setArchitectureTab('encoder')}>Encoder-only</button>
                  <button type="button" className={architectureTab === 'decoder' ? 'tab-btn active' : 'tab-btn'} onClick={() => setArchitectureTab('decoder')}>Decoder-only</button>
                  <button type="button" className={architectureTab === 'seq2seq' ? 'tab-btn active' : 'tab-btn'} onClick={() => setArchitectureTab('seq2seq')}>Encoder-decoder</button>
                </div>
                {architectureTab === 'encoder' && (
                  <div className="architecture-detail">
                    <h3>Encoder-only Transformer</h3>
                    <p><strong>Purpose:</strong> Understand input text and create contextual representations.</p>
                    <p><strong>Use cases:</strong> Text classification, sentiment analysis and concept classification.</p>
                    <p><strong>Attention:</strong> Bidirectional self-attention; each token can use context from both directions.</p>
                    <code>services/mod2_transformers/train_classifier.py</code>
                  </div>
                )}
                {architectureTab === 'decoder' && (
                  <div className="architecture-detail">
                    <h3>Decoder-only Transformer</h3>
                    <p><strong>Purpose:</strong> Generate text one token at a time.</p>
                    <p><strong>Use cases:</strong> Question generation, text completion and conversational responses.</p>
                    <p><strong>Attention:</strong> Causal self-attention; each token can attend only to previous tokens.</p>
                    <code>train_baseline.py</code> &amp; <code>sampling.py</code>
                    <p>Sampling controls: temperature, top-k and top-p.</p>
                  </div>
                )}
                {architectureTab === 'seq2seq' && (
                  <div className="architecture-detail">
                    <h3>Encoder-decoder Transformer</h3>
                    <p><strong>Purpose:</strong> Convert an input sequence into a different output sequence.</p>
                    <p><strong>Use cases:</strong> Summarisation, translation and text transformation.</p>
                    <p><strong>Attention:</strong> Encoder self-attention, decoder causal attention and cross-attention.</p>
                    <code>train_seq2seq_summary.py</code>
                  </div>
                )}
                <h3>Documented Hyperparameter Configuration</h3>
                <table className="hyperparameter-table">
                  <thead><tr><th>Parameter</th><th>Decoder / LM</th><th>Classifier</th><th>Reason</th></tr></thead>
                  <tbody>
                    <tr><td>Learning rate</td><td>3e-4</td><td>5e-4</td><td>AdamW training; classifier uses warmup and cosine decay.</td></tr>
                    <tr><td>Batch size</td><td>8</td><td>8</td><td>Limits memory use on small training splits.</td></tr>
                    <tr><td>Epochs</td><td>5</td><td>10</td><td>Classifier selects the best validation-loss checkpoint.</td></tr>
                    <tr><td>Dropout</td><td>0.10</td><td>0.15</td><td>Stronger classifier regularisation for small datasets.</td></tr>
                    <tr><td>Weight decay</td><td>0.01</td><td>0.01</td><td>Regularises model weights during AdamW training.</td></tr>
                  </tbody>
                </table>
                <p className="muted">Values documented in docs/architecture.md (hyperparameter table).</p>
              </div>
            </div>
          )}

              <div className="result-card mod2-report">
                <h2>Training Reports &amp; Evaluation</h2>
                <p>Upload a JSON report generated by your Module 2 training or sampling scripts.</p>
                <input
                  type="file"
                  accept=".json,application/json"
                  onChange={(e) => {
                    const file = e.target.files?.[0]
                    if (file) void loadMod2Report(file)
                    e.target.value = ''
                  }}
                />
                {mod2ReportError && <p role="alert">{mod2ReportError}</p>}
                {mod2Report && (
                  <div>
                    <h3>Loaded Report</h3>
                    {Array.isArray(mod2Report.history) && (
                      <>
                        <h4>Training Loss History</h4>
                        <table className="hyperparameter-table">
                          <thead><tr><th>Epoch</th><th>Train Loss</th><th>Validation Loss</th><th>Validation PPL</th></tr></thead>
                          <tbody>
                            {mod2Report.history.map((item, index) => {
                              const row = item as Record<string, unknown>
                              return (
                                <tr key={index}>
                                  <td>{String(row.epoch ?? '-')}</td>
                                  <td>{String(row.train_loss ?? '-')}</td>
                                  <td>{String(row.val_loss ?? '-')}</td>
                                  <td>{String(row.val_ppl ?? '-')}</td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </>
                    )}
                    {Array.isArray(mod2Report.sampling) && (
                      <>
                        <h4>Sampling Experiments</h4>
                        <pre>{JSON.stringify(mod2Report.sampling, null, 2)}</pre>
                      </>
                    )}
                    {Array.isArray(mod2Report.confusion_matrix) && (
                      <>
                        <h4>Confusion Matrix</h4>
                        <pre>{JSON.stringify(mod2Report.confusion_matrix, null, 2)}</pre>
                      </>
                    )}
                  </div>
                )}
              </div>

          {activeModule?.id === 3 && (
            <div className="module-detail tutor-panel">
              <button className="back-button" onClick={() => setSelectedModule(null)}>← Back to dashboard</button>
              <span className="dashboard-kicker">MODULE 03 / CITATION-GROUNDED RAG</span>
              <h1>Knowledge Base Q&amp;A</h1>
              <form onSubmit={(e) => void runRagAnswer(e)} className="tutor-form">
                <input id="mod3-rag-question" name="ragQuestion" aria-label="RAG question" value={ragQuestion} onChange={(e) => setRagQuestion(e.target.value)} placeholder="Ask a question grounded in ML course notes..." />
                <div className="tab-row">
                  <button className="login-button" type="submit" disabled={busy}>
                    {busy ? 'Retrieving...' : 'Ask with Top-5 Citations'}
                  </button>
                  {ragResult && (
                    <button type="button" className="tab-btn active" onClick={() => setDrawerOpen((v) => !v)}>
                      {drawerOpen ? 'Hide' : 'Show'} Citations Drawer ({ragResult.citations.length})
                    </button>
                  )}
                </div>
              </form>
              {ragResult && (
                <div className="result-card">
                  <p>
                    <strong>Status:</strong> {ragResult.abstained ? '⚠️ Abstained (no supporting source)' : `✅ Grounded (${ragResult.provider})`}
                  </p>
                  <p>{ragResult.answer}</p>
                </div>
              )}
              {drawerOpen && ragResult && (
                <aside className="citations-drawer">
                  <h3>Retrieved Chunks &amp; Sources</h3>
                  {ragResult.citations.length === 0 ? (
                    <p>{ragResult.abstention_reason || 'No chunks met minimum score threshold.'}</p>
                  ) : (
                    ragResult.citations.map((c, i) => (
                      <div key={i} className="citation-item">
                        <strong>[{i + 1}] {c.title || c.source_id}</strong>
                        <small>{c.source_id} • score {c.score?.toFixed(3)}</small>
                        <p>{c.snippet}</p>
                      </div>
                    ))
                  )}
                </aside>
              )}
            </div>
          )}

          {activeModule?.id === 4 && (
            <div className="module-detail tutor-panel">
              <button className="back-button" onClick={() => setSelectedModule(null)}>← Back to dashboard</button>
              <span className="dashboard-kicker">MODULE 04 / FACULTY &amp; ADMIN</span>
              <h1>Offline PEFT / QLoRA Fine-Tuning</h1>
              <p>Default offline model: <code>Qwen/Qwen2.5-3B-Instruct</code> (Apache-2.0, 4-bit NF4 QLoRA). Protected by RBAC (<code>faculty</code> / <code>admin</code>).</p>
              <button className="login-button" type="button" onClick={() => void checkMod4Access()} disabled={busy}>
                Test RBAC Access (/api/mod4/health)
              </button>
              {mod4Status && <div className="result-card"><p>{mod4Status}</p></div>}
              {(session?.user.role === 'faculty' || session?.user.role === 'admin') && (
                <div className="result-card mod4-comparison">
                  <h2>Base vs Fine-Tuned Model Comparison</h2>
                  <p>Upload the JSON report generated by eval_compare.py.</p>
                  <input
                    type="file"
                    accept=".json,application/json"
                    onChange={(e) => {
                      const file = e.target.files?.[0]
                      if (file) void loadMod4Report(file)
                      e.target.value = ''
                    }}
                  />
                  {mod4ReportError && <p role="alert">{mod4ReportError}</p>}

                  {mod4Report && (
                    <>
                      <h3>Evaluation Summary</h3>
                      <table className="hyperparameter-table">
                        <thead><tr><th>Metric</th><th>Base</th><th>Fine-tuned</th></tr></thead>
                        <tbody>
                          {[
                            ['Mean Score', 'base_mean_score', 'finetuned_mean_score'],
                            ['Token F1', 'base_mean_token_f1', 'finetuned_mean_token_f1'],
                            ['Keyword Recall', 'base_mean_keyword_recall', 'finetuned_mean_keyword_recall'],
                          ].map(([label, base, tuned]) => (
                            <tr key={label}>
                              <td>{label}</td>
                              <td>{String((mod4Report.summary as Record<string, unknown>)[base] ?? '-')}</td>
                              <td>{String((mod4Report.summary as Record<string, unknown>)[tuned] ?? '-')}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>

                      <p>
                        Cases: {String((mod4Report.summary as Record<string, unknown>).total_cases ?? '-')} |
                        Wins: {String((mod4Report.summary as Record<string, unknown>).wins_finetuned ?? '-')} |
                        Ties: {String((mod4Report.summary as Record<string, unknown>).ties ?? '-')} |
                        Losses: {String((mod4Report.summary as Record<string, unknown>).losses_finetuned ?? '-')}
                      </p>

                      <h3>Individual Comparisons</h3>
                      <div className="table-scroll">
                        <table className="hyperparameter-table">
                          <thead><tr><th>Question</th><th>Base Answer</th><th>Fine-tuned Answer</th><th>Base Score</th><th>Fine-tuned Score</th><th>Winner</th></tr></thead>
                          <tbody>
                            {(mod4Report.comparisons as Record<string, unknown>[]).map((item: Record<string, unknown>, i: number) => (
                              <tr key={String(item.id ?? i)}>
                                <td>{String(item.question ?? '-')}</td>
                                <td>{String(item.base_answer ?? '-')}</td>
                                <td>{String(item.finetuned_answer ?? '-')}</td>
                                <td>{String(item.base_score ?? '-')}</td>
                                <td>{String(item.finetuned_score ?? '-')}</td>
                                <td>{String(item.winner ?? '-')}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <h3>Training Curve</h3>
                      {Array.isArray(mod4Report.training_curve) && mod4Report.training_curve.length > 0 ? (
                        <table className="hyperparameter-table">
                          <thead><tr><th>Epoch</th><th>Train Loss</th><th>Validation Loss</th></tr></thead>
                          <tbody>
                            {mod4Report.training_curve.map((point: Record<string, unknown>, i: number) => (
                              <tr key={i}>
                                <td>{String(point.epoch ?? '-')}</td>
                                <td>{String(point.train_loss ?? '-')}</td>
                                <td>{String(point.val_loss ?? '-')}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : <p>No training curve provided yet.</p>}
                    </>
                  )}
                </div>
              )}

            </div>
          )}

          {!activeModule && (
            <>
              <section className="dashboard-hero">
                <div>
                  <span className="dashboard-kicker">YOUR AI LEARNING SPACE</span>
                  <h1>Think. Explore.<br /><span>Master the maths.</span></h1>
                  <p>Worked steps, loss-curve diagnosis, Transformers, RAG citations, and offline fine-tuning.</p>
                </div>
                <div className="hero-symbol">ML<span>✦</span></div>
              </section>

              <section className="stats-grid">
                <div className="stat-card">
                  <span>PROGRESS EVENTS</span>
                  <strong>{progress ? String(progress.total_events).padStart(2, '0') : '00'}</strong>
                  <small>{progress ? `${progress.completed_events} completed` : 'Start a module'}</small>
                </div>
                <div className="stat-card">
                  <span>YOUR ROLE</span>
                  <strong>{displayRole}</strong>
                  <small>JWT verified</small>
                </div>
                <div className="stat-card">
                  <span>MODULES PRACTICED</span>
                  <strong>{progress ? progress.modules_practiced.length : 0} / 4</strong>
                  <small>{progress?.average_score != null ? `Avg ${(progress.average_score * 100).toFixed(0)}%` : 'No scores yet'}</small>
                </div>
              </section>

              <section className="modules-section">
                <div className="section-heading">
                  <div>
                    <span className="dashboard-kicker">LEARNING HISTORY</span>
                    <h2>Your recent activity</h2>
                  </div>
                  <button
                    className="tab-btn"
                    type="button"
                    onClick={() => setActivityOpen((open) => !open)}
                  >
                    {activityOpen ? 'Hide activity' : 'View activity'}
                  </button>
                </div>

                {activityOpen && (
                  <div className="result-card activity-table-wrapper">
                    {(progress?.events ?? []).length === 0 ? (
                      <p>No learning activity recorded yet. Start a module to see your history.</p>
                    ) : (
                      <table className="activity-table">
                        <thead>
                          <tr>
                            <th>Module</th>
                            <th>Topic</th>
                            <th>Score</th>
                            <th>Status</th>
                            <th>Date</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(progress?.events ?? []).slice().reverse().map((event) => (
                            <tr key={event.event_id}>
                              <td>{event.module.toUpperCase()}</td>
                              <td>{event.topic}</td>
                              <td>{event.score == null ? '—' : `${(event.score * 100).toFixed(0)}%`}</td>
                              <td>{event.completed ? 'Completed' : 'In progress'}</td>
                              <td>{new Date(event.created_at).toLocaleString()}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                )}

                {(session?.user.role === 'faculty' || session?.user.role === 'admin') && (
                  <section className="faculty-progress-section">
                    <div className="section-heading">
                      <div>
                        <span className="dashboard-kicker">FACULTY / ADMIN</span>
                        <h2>Learner progress lookup</h2>
                      </div>
                    </div>

                    <div className="result-card">
                      <div className="progress-lookup-controls">
                        <input
                          id="faculty-learner-id"
                          name="learnerId"
                          type="text"
                          value={learnerId}
                          onChange={(event) => setLearnerId(event.target.value)}
                          placeholder="Enter learner ID"
                          aria-label="Learner ID"
                        />
                        <button
                          className="tab-btn"
                          type="button"
                          onClick={fetchLearnerProgress}
                          disabled={busy}
                        >
                          {busy ? 'Loading...' : 'View progress'}
                        </button>
                      </div>

                      {learnerProgressError && (
                        <p role="alert" className="api-error">
                          {learnerProgressError}
                        </p>
                      )}

                      {learnerProgress && (
                        <>
                          <p><strong>Learner:</strong> {learnerProgress.user_id}</p>
                          <p><strong>Total events:</strong> {learnerProgress.total_events}</p>
                          <p><strong>Completed:</strong> {learnerProgress.completed_events}</p>
                          <p>
                            <strong>Average score:</strong>{' '}
                            {learnerProgress.average_score == null
                              ? '—'
                              : `${(learnerProgress.average_score * 100).toFixed(0)}%`}
                          </p>

                          <div className="activity-table-wrapper">
                            {learnerProgress.events.length === 0 ? (
                              <p>No learning activity recorded for {learnerProgress.user_id} yet.</p>
                            ) : (
                              <table className="activity-table">
                                <thead>
                                  <tr>
                                    <th>Module</th>
                                    <th>Topic</th>
                                    <th>Score</th>
                                    <th>Status</th>
                                    <th>Date</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {learnerProgress.events.slice().reverse().map((event) => (
                                    <tr key={event.event_id}>
                                      <td>{event.module.toUpperCase()}</td>
                                      <td>{event.topic}</td>
                                      <td>
                                        {event.score == null
                                          ? '—'
                                          : `${(event.score * 100).toFixed(0)}%`}
                                      </td>
                                      <td>{event.completed ? 'Completed' : 'In progress'}</td>
                                      <td>{new Date(event.created_at).toLocaleString()}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                  </section>
                )}

                <div className="section-heading">
                  <div>
                    <span className="dashboard-kicker">EXPLORE THE PLATFORM</span>
                    <h2>Your learning modules</h2>
                  </div>
                  <span className="module-count">04 MODULES</span>
                </div>

                <div className="module-grid">
                  {MODULES.map((m) => {
                    const isRestricted = m.id === 4 && session.user.role === 'learner'
                    return (
                      <button className="module-card" key={m.id} onClick={() => setSelectedModule(m.id)}>
                        <div className="module-card-top">
                          <span className="module-icon">{m.icon}</span>
                          <span className="module-number">0{m.id}</span>
                        </div>
                        <span className="module-tag">{isRestricted ? '🔒 FACULTY / ADMIN' : m.tag}</span>
                        <h3>{m.title}</h3>
                        <p>{m.subtitle}</p>
                        <div className="module-card-bottom">
                          <span>{isRestricted ? 'Restricted (test 403)' : 'Open workspace'}</span>
                          <span>↗</span>
                        </div>
                      </button>
                    )
                  })}
                </div>
              </section>

              <footer className="dashboard-footer">
                ML CONCEPT TUTOR <span>✦</span> SDP PROJECT #42
              </footer>
            </>
          )}
        </section>
      </main>
    )
  }

  return (
    <main className="app-shell">
      <section className="visual-panel">
        <div className="grid-background"></div>
        <div className="glow glow-one"></div>
        <div className="glow glow-two"></div>

        <header className="top-brand">
          <div className="mini-logo">ML</div>
          <span>ML<span className="brand-light"> / TUTOR</span></span>
        </header>

        <div className="visual-content">
          <div className="eyebrow">
            <span className="live-dot"></span>
            SDP PROJECT #42 • JWT RBAC ENABLED
          </div>
          <h1>
            Think deeper.<br />
            <span>Worked maths.</span><br />
            Real intuition.
          </h1>
          <p className="hero-description">
            Interpret loss curves and confusion matrices with worked formulas,
            citations from trusted ML notes, and role-gated fine-tuning.
          </p>
          <div className="neural-scene">
            <div className="orbit orbit-one"></div>
            <div className="orbit orbit-two"></div>
            <div className="orbit orbit-three"></div>
            <div className="neural-core">
              <span>ML</span>
              <small>TUTOR #42</small>
            </div>
            <div className="floating-node node-one">Loss Curves</div>
            <div className="floating-node node-two">Confusion Matrix</div>
            <div className="floating-node node-three">Transformers</div>
            <div className="floating-node node-four">RAG Citations</div>
            <div className="floating-node node-five">QLoRA PEFT</div>
          </div>
        </div>

        <footer className="visual-footer">
          <span>01 — DIAGNOSE</span>
          <span>02 — EXPLAIN</span>
          <span>03 — CITE</span>
        </footer>
      </section>

      <section className="login-panel">
        <div className="login-top">
          <span className="secure-label"><span className="live-dot"></span> JWT SECURED GATEWAY</span>
          <span className="version-label">PLATFORM v1.0</span>
        </div>

        <div className="login-content">
          <div className="welcome-tag">DEMO EVALUATOR ACCESS</div>
          <h2>Continue your<br /><span>learning journey.</span></h2>
          <p className="login-description">Pick a demo role to prefill credentials, then sign in via <code>/auth/login</code>.</p>

          <form onSubmit={(e) => void handleLogin(e)}>
            <span className="form-label" id="demo-role-label">DEMO ROLE</span>
            <div className="role-options" role="group" aria-labelledby="demo-role-label">
              {(['learner', 'faculty', 'admin'] as Role[]).map((r) => (
                <button
                  key={r}
                  type="button"
                  className={rolePreset === r ? 'role-button active' : 'role-button'}
                  onClick={() => applyDemoRole(r)}
                >
                  {DEMO_ACCOUNTS[r].label}
                </button>
              ))}
            </div>

            <label htmlFor="email">EMAIL ADDRESS</label>
            <input id="email" name="email" type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} />

            <label htmlFor="password">PASSWORD</label>
            <input id="password" name="password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />

            <button className="login-button" type="submit" disabled={authLoading}>
              {authLoading ? 'Signing in...' : 'Sign In to Workspace ↗'}
            </button>
          </form>

          {authError && <div className="message">{authError}</div>}

          <div className="login-bottom">
            <span>ARGON2ID + JWT ROTATION</span>
            <span>SDP #42 ✦</span>
          </div>
        </div>
        <div className="panel-decoration">ML.</div>
      </section>
    </main>
  )
}

export default App
