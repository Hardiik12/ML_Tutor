
import { useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'

type Role = 'Learner' | 'Faculty' | 'Admin'

const modules = [
  {
    id: 1,
    title: 'Multimodal AI Tutor',
    subtitle: 'Learn through text, images, audio and video.',
    description: 'Get AI-powered explanations, formulas, worked steps, audio transcription and video summaries.',
    icon: '✦',
    tag: 'MULTIMODAL AI',
  },
  {
    id: 2,
    title: 'Transformer Models',
    subtitle: 'Explore how modern language models work.',
    description: 'Understand encoder-only, decoder-only and encoder-decoder architectures, training and evaluation.',
    icon: '◈',
    tag: 'DEEP LEARNING',
  },
  {
    id: 3,
    title: 'RAG Knowledge Tutor',
    subtitle: 'Learn using trusted learning materials.',
    description: 'Ask questions, retrieve relevant knowledge chunks and explore answers with source citations.',
    icon: '⌘',
    tag: 'RETRIEVAL AI',
  },
  {
    id: 4,
    title: 'Fine-tuned AI Tutor',
    subtitle: 'Experience domain-specific AI learning.',
    description: 'Explore fine-tuned models, compare outputs and understand model evaluation.',
    icon: '◎',
    tag: 'MODEL TRAINING',
  },
]

function App() {
  const [role, setRole] = useState<Role>('Learner')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [message, setMessage] = useState('')
  const [loggedIn, setLoggedIn] = useState(false)
  const [selectedModule, setSelectedModule] = useState<number | null>(null)

  function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    if (!email || !password) {
      setMessage('Please enter your email and password.')
      return
    }

    setMessage('')
    setLoggedIn(true)
  }

  function logout() {
    setLoggedIn(false)
    setSelectedModule(null)
    setPassword('')
    setMessage('')
  }

  if (loggedIn) {
    const activeModule = modules.find((module) => module.id === selectedModule)

    return (
      <main className="dashboard">
        <aside className="dashboard-sidebar">
          <div className="dashboard-brand">
            <div className="mini-logo">ML</div>
            <span>ML / TUTOR</span>
          </div>

          <div className="sidebar-label">WORKSPACE</div>
          <button className="sidebar-link active" onClick={() => setSelectedModule(null)}>
            <span>⌂</span> Dashboard
          </button>

          <div className="sidebar-label">LEARNING</div>
          {modules.map((module) => (
            <button
              key={module.id}
              className={`sidebar-link ${selectedModule === module.id ? 'active' : ''}`}
              onClick={() => setSelectedModule(module.id)}
            >
              <span>{module.icon}</span> Module {module.id}
            </button>
          ))}

          <div className="sidebar-user">
            <div className="avatar">{role[0]}</div>
            <div>
              <strong>{role}</strong>
              <small>{email}</small>
            </div>
          </div>
        </aside>

        <section className="dashboard-main">
          <header className="dashboard-header">
            <div>
              <span className="dashboard-kicker">ML CONCEPT TUTOR / WORKSPACE</span>
              <p>Welcome, {role} ✦</p>
            </div>
            <button className="logout-button" onClick={logout}>Log out ↗</button>
          </header>

          {activeModule ? (
            <div className="module-detail">
              <button className="back-button" onClick={() => setSelectedModule(null)}>
                ← Back to dashboard
              </button>
              <div className="detail-icon">{activeModule.icon}</div>
              <span className="dashboard-kicker">{activeModule.tag}</span>
              <h1>{activeModule.title}</h1>
              <p>{activeModule.description}</p>
              <div className="coming-soon">
                <span>✦</span>
                <div>
                  <strong>Learning workspace</strong>
                  <p>This module's learning interface will be connected next.</p>
                </div>
              </div>
            </div>
          ) : (
            <>
              <section className="dashboard-hero">
                <div>
                  <span className="dashboard-kicker">YOUR AI LEARNING SPACE</span>
                  <h1>Think. Explore.<br /><span>Understand AI.</span></h1>
                  <p>Your journey into machine learning starts here. Choose a module and explore concepts at your own pace.</p>
                </div>
                <div className="hero-symbol">ML<span>✦</span></div>
              </section>

              <section className="stats-grid">
                <div className="stat-card">
                  <span>AVAILABLE MODULES</span>
                  <strong>04</strong>
                  <small>Learning pathways</small>
                </div>
                <div className="stat-card">
                  <span>YOUR ROLE</span>
                  <strong>{role}</strong>
                  <small>Current workspace</small>
                </div>
                <div className="stat-card">
                  <span>LEARNING STATUS</span>
                  <strong>Ready</strong>
                  <small>Start exploring</small>
                </div>
              </section>

              <section className="modules-section">
                <div className="section-heading">
                  <div>
                    <span className="dashboard-kicker">EXPLORE THE PLATFORM</span>
                    <h2>Your learning modules</h2>
                  </div>
                  <span className="module-count">04 MODULES</span>
                </div>

                <div className="module-grid">
                  {modules.map((module) => (
                    <button
                      className="module-card"
                      key={module.id}
                      onClick={() => setSelectedModule(module.id)}
                    >
                      <div className="module-card-top">
                        <span className="module-icon">{module.icon}</span>
                        <span className="module-number">0{module.id}</span>
                      </div>
                      <span className="module-tag">{module.tag}</span>
                      <h3>{module.title}</h3>
                      <p>{module.subtitle}</p>
                      <div className="module-card-bottom">
                        <span>Explore module</span>
                        <span>↗</span>
                      </div>
                    </button>
                  ))}
                </div>
              </section>

              <footer className="dashboard-footer">
                ML CONCEPT TUTOR <span>✦</span> BUILT FOR CURIOUS MINDS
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
            INTELLIGENT LEARNING ENVIRONMENT
          </div>

          <h1>
            Think deeper.<br />
            <span>Learn smarter.</span><br />
            Build intelligence.
          </h1>

          <p className="hero-description">
            Explore machine learning through intelligent explanations,
            interactive concepts and AI-powered learning experiences.
          </p>

          <div className="neural-scene">
            <div className="orbit orbit-one"></div>
            <div className="orbit orbit-two"></div>
            <div className="orbit orbit-three"></div>
            <div className="neural-core">
              <span>ML</span>
              <small>INTELLIGENCE</small>
            </div>
            <div className="floating-node node-one">Neural Networks</div>
            <div className="floating-node node-two">Deep Learning</div>
            <div className="floating-node node-three">Prediction</div>
            <div className="floating-node node-four">Algorithms</div>
            <div className="floating-node node-five">Data Science</div>
          </div>
        </div>

        <footer className="visual-footer">
          <span>01 — LEARN</span>
          <span>02 — EXPLORE</span>
          <span>03 — MASTER</span>
        </footer>
      </section>

      <section className="login-panel">
        <div className="login-top">
          <span className="secure-label">
            <span className="live-dot"></span>
            YOUR LEARNING SPACE
          </span>
          <span className="version-label">PLATFORM v1.0</span>
        </div>

        <div className="login-content">
          <div className="welcome-tag">WELCOME BACK</div>
          <h2>Continue your<br /><span>learning journey.</span></h2>

          <p className="login-description">
            Sign in to access your personalized ML learning workspace.
          </p>

          <form onSubmit={handleLogin}>
            <label>ACCESS AS</label>
            <div className="role-options">
              {(['Learner', 'Faculty', 'Admin'] as Role[]).map((item) => (
                <button
                  key={item}
                  type="button"
                  className={role === item ? 'role-button active' : 'role-button'}
                  onClick={() => setRole(item)}
                >
                  {item}
                </button>
              ))}
            </div>

            <label htmlFor="email">EMAIL ADDRESS</label>
            <input
              id="email"
              type="email"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />

            <label htmlFor="password">PASSWORD</label>
            <input
              id="password"
              type="password"
              placeholder="Enter your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />

            <button className="login-button" type="submit">
              Enter Workspace <span>↗</span>
            </button>
          </form>

          {message && <div className="message">{message}</div>}

          <div className="login-bottom">
            <span>AI-POWERED LEARNING</span>
            <span>BUILT FOR CURIOSITY ✦</span>
          </div>
        </div>

        <div className="panel-decoration">ML.</div>
      </section>
    </main>
  )
}

export default App
