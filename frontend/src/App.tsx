import './App.css'
import LivePanel from './LivePanel'
import UploadPanel from './UploadPanel'

export default function App() {
  return (
    <main>
      <h1>Motion Detection</h1>
      <div className="grid">
        <LivePanel />
        <UploadPanel />
      </div>
    </main>
  )
}
