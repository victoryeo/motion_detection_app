import './App.css'
import ImagePanel from './ImagePanel'
import LivePanel from './LivePanel'
import UploadPanel from './UploadPanel'

export default function App() {
  return (
    <>
      <header className="app-header">
        <div className="app-header-inner">
          <CameraIcon />
          <h1>Motion Detection</h1>
        </div>
      </header>
      <main>
        <div className="grid">
          <LivePanel />
          {/* Right column: video upload with image upload below it. */}
          <div className="column">
            <UploadPanel />
            <ImagePanel />
          </div>
        </div>
      </main>
    </>
  )
}

// Video camera with motion lines; inherits the header text colour.
function CameraIcon() {
  return (
    <svg className="app-icon" viewBox="0 0 24 24" width="28" height="28" fill="none"
      stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"
      aria-hidden="true">
      <path d="M2 5h1.5M1 9h2.5M2 13h1.5" />
      <rect x="6" y="5" width="11" height="12" rx="2" />
      <path d="m17 9 5-3v10l-5-3" />
      <circle cx="11.5" cy="11" r="2.5" />
    </svg>
  )
}
