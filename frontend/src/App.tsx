import './App.css'
import ImagePanel from './ImagePanel'
import LivePanel from './LivePanel'
import UploadPanel from './UploadPanel'

export default function App() {
  return (
    <main>
      <h1>Motion Detection</h1>
      <div className="grid">
        <LivePanel />
        {/* Right column: video upload with image upload below it. */}
        <div className="column">
          <UploadPanel />
          <ImagePanel />
        </div>
      </div>
    </main>
  )
}
