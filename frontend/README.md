# Research-X frontend

Next.js + TypeScript + Tailwind UI for Research-X. See the [root README](../README.md) for the full project.

```bash
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev
```

Main pieces: `app/page.tsx` (search page), `components/` (SearchBar, PaperCard, InsightsPanel, ReaderModal), `lib/api.ts` (backend client).
