# Motion Detection frontend

React + TypeScript (Vite) UI for the FastAPI backend in `../fastAPI`.

- **Live camera**: start/stop the attached camera, watch the annotated MJPEG feed,
  see motion status and PyTorch top-3 predictions (polled every 0.5 s).
- **Upload video**: pick a video file, run motion detection, and click an event
  row to jump the preview to that time.

## Run

Start the backend first (port 8000):

    cd ../fastAPI
    source .venv/bin/activate
    uvicorn app.main:app --reload

Then the frontend:

    npm install
    npm run dev

Open http://localhost:5173. Requests to `/api/*` are proxied to the backend
(see `vite.config.ts`), so no CORS setup is needed. Set `API_URL` to point the
proxy at a different backend, e.g. `API_URL=http://192.168.1.10:8000 npm run dev`.

The proxy only exists in the dev server. For a production build (`npm run build`),
serve `dist/` behind a reverse proxy that forwards `/api` to the backend.
