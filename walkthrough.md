# Security Summary

## Authentication, Admin Access & API Boundaries
- **Server-Verified Google/Firebase Tokens**: Every Gemini generation/analysis endpoint (`/api/generate-plan`, `/api/regenerate-day`, `/api/coach`, `/api/analyze-screenshot`, `/api/insights-summary`, `/api/analyze-voice`), user endpoint (`/api/user/me`, `/api/redeem-code`, `/api/feedback`), and admin endpoint (`/api/admin/*`) verifies the Firebase ID token on the server via the Firebase Admin SDK and requires `emailVerified === true` (returning `401`/`403` JSON when missing, invalid, or unverified).
- **Server-Only Admin Check (`ADMIN_EMAIL`)**: Admin status (`/api/auth/admin-check` and all `/api/admin/*` endpoints) is evaluated strictly on the server by matching the verified Firebase ID token email against `ADMIN_EMAIL` (with a startup warning logged if `ADMIN_EMAIL` is unset). No frontend role flag or editable database field grants admin privileges.
- **Rate Limiting & Proxy Trust**: Express `trust proxy` is set to `1` and per-user/per-IP rate limiting derives client IP from `req.ip` rather than trusting raw `X-Forwarded-For` headers directly.
- **Request Body & URL Hardening**: Incoming JSON bodies are coerced safely with `asRecord(req.body)` across all POST/PUT handlers so `null`, array, or primitive payloads cannot trigger runtime `TypeError` crashes; numeric admin inputs (`expiryDays`, `extraPlans`, limits) enforce `Number.isFinite` and bounded ranges. External trend links rendered in the plan view validate `http:`/`https:` protocols before creating clickable links.
- **JSON API 404 & Error Handling**: Unknown `/api` and `/api/*` endpoints return JSON `404` (`{"error":"API endpoint not found."}`) instead of falling through to `index.html`, and Express error middleware returns JSON error payloads for all API routes while preserving SPA HTML routes.

## Firestore Rules & Persistence Architecture
- **Strict Client Rules (`firestore.rules`)**: Verified user identity (`isVerifiedUser()`) and ownership (`isOwner(userId)`) are enforced on `/users/{userId}` and `/users/{userId}/plans/{planId}`. Plan types, expiry, usage limits, block status, role/admin status, codes, audit logs, admin settings, feedback, and error logs are protected against direct client tampering.
- **Server Disk Store Note**: Operational admin/usage state (`.data/reelplan-server-state.json`) currently persists to the container's local disk because server-side Firebase Admin Firestore/Auth writes depend on GCP IAM permissions (`roles/datastore.user`) for the managed Firebase project. Plan documents and user-owned results for signed-in users persist in Cloud Firestore.

## Gemini Reliability & Frontend Crash Protections
- **Structured Outputs, Token Budgets, Timeouts & Retries**: All Gemini calls use `responseMimeType: "application/json"`, explicit response schemas, raised token budgets with bounded thinking budgets, retry logic, and generous timeouts (`/api/coach` raised to 35s), plus disconnect guards between `/api/generate-plan` SSE batches.
- **Null-Safe Rendering & Async Error Surfacing**: Added `Array.isArray` / `Number.isFinite` checks across plan cards, charts, redemptions, and SSE stream parsing, along with `try/catch` blocks and inline error banners for Firestore sync, day metric saves, plan deletion, promo redemption, feedback submission, and PDF export.

## PoC Verification
- **Type Check**: `npm run lint` (`tsc --noEmit`) — Passed (`exit code 0`).
- **Firestore Rules Validation & Deploy**: `npx eslint firestore.rules` — Passed (`exit code 0`), followed by deployment of `firestore.rules` to Firebase.
- **Production Build**: `npm run build` (`vite build`) — Passed with 0 errors and 0 chunk/environment warnings (largest chunk: 466.20 kB).
- **Live HTTP Endpoint & Security Probes** (Dev server on port 3000 & standalone production `node server.ts` check on port 3099):
  - `GET /api/health` -> `200 application/json`
  - `GET /api/public-config` -> `200 application/json`
  - `GET /api/auth/admin-check` (unauthenticated) -> `200 application/json` (`{"isAdmin":false}`)
  - `GET /api/user/me`, `GET /api/admin/overview`, `GET /api/admin/export/users.csv`, and `POST` to `/api/redeem-code`, `/api/feedback`, `/api/analyze-screenshot`, `/api/insights-summary`, `/api/analyze-voice`, `/api/generate-plan`, `/api/regenerate-day`, `/api/coach` without valid auth -> `401 application/json`
  - Forged bearer token (`Authorization: Bearer forged.token.test`) on `GET /api/admin/overview` and `POST /api/coach` -> `401 application/json`
  - Malformed JSON on `POST /api/coach` -> `400 application/json`
  - Unknown `/api` and `/api/nonexistent` routes (dev & prod) -> `404 application/json` (`{"error":"API endpoint not found."}`)
  - Frontend SPA routes (`/`, `/plans`, `/coach`, `/learn`, `/progress`, `/pricing`, `/admin`) -> `200 text/html`
