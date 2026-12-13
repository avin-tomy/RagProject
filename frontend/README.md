# Frontend

React 19 + Vite single-page app for RAG Studio: sign up / log in, upload PDFs (optionally with a knowledge graph), watch indexing progress, filter documents, and chat with cited answers.

```bash
npm install
npm run dev      # http://localhost:5173 (expects the API on http://localhost:3001)
npm run build    # production build into dist/, served by the backend
```

## Structure

```
src/
  main.jsx               entry point
  App.jsx                routes (login, signup, dashboard, chat)
  context/AuthContext    auth state and authenticated fetch
  pages/                 Login, Signup, Dashboard, Chat
  components/            UploadZone, PdfList, ChatPanel
  index.css, styles.css  global styles
public/favicon.svg
```

See the root [README](../README.md) for the backend, configuration and deployment.
