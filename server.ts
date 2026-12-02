import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import compression from 'compression';
import express, { type NextFunction, type Request, type Response } from 'express';
import { getApp, getApps, initializeApp } from 'firebase-admin/app';
import { getAuth, type DecodedIdToken } from 'firebase-admin/auth';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  addUserFeedback,
  appendAuditLog,
  applyAdminUserAction,
  buildOverviewData,
  canUserGeneratePlan,
  computeUserEntitlements,
  createPromoCodes,
  deactivatePromoCode,
  exportCodesCsv,
  exportUsersCsv,
  getAdminSettings,
  getPublicAppConfig,
  getUserPlansReadOnly,
  isMaintenanceModeEnabled,
  isUserBlocked,
  listAuditLogs,
  listFeedback,
  listPromoCodes,
  recordGeminiCallFailure,
  recordGeminiCallSuccess,
  recordPlanGenerated,
  redeemPromoCodeForUser,
  searchUsers,
  touchUserRecord,
  updateAdminSettings,
} from './server/adminStore.ts';
import {
  FACE_LABELS,
  FIELD_LIMITS,
  GEAR_LABELS,
  GOAL_LABELS,
  TONE_LABELS,
  type AdminSettingsData,
  type CreatorGoal,
  type CreatorVoiceProfile,
  type ExtractedReelRow,
  type FaceOnCamera,
  type GearLevel,
  type InsightsSummary,
  type InstagramInsightsData,
  type PastPostEntry,
  type PlanInput,
  type PlanLanguage,
  type PlanTier,
  type PlanTimings,
  type PlanTone,
  type PreviousResultItem,
  type PromoCodeType,
  type ReelCoachResult,
  type ReelDayPlan,
  type ReelFormat,
  type ScriptSection,
  type TrendSource,
} from './src/types/reelplan.ts';

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

// Gemini 4 Flash primary (per gemini-api guidance); Flash Lite fallback if primary hits quota/rate limits
const PRIMARY_MODEL = 'gemini-4-hydrogen';
const FALLBACK_MODEL = 'gemini-3.1-flash-lite';
const CALL_TIMEOUT_MS = 50_000;
const FAST_CALL_TIMEOUT_MS = 25_000;
const TREND_TIMEOUT_MS = 4_500;
const RETRY_DELAYS_MS = [2000, 5000, 10000];
const MODEL_QUOTA_COOLDOWN_MS = 5 * 60_000;
const GROUNDING_QUOTA_COOLDOWN_MS = 10 * 60_000;
const BATCH_MAX_OUTPUT_TOKENS = 16384;
const SINGLE_DAY_MAX_OUTPUT_TOKENS = 8192;
const COACH_MAX_OUTPUT_TOKENS = 8192;
const AUX_MAX_OUTPUT_TOKENS = 4096;
const modelQuotaCooldownUntil = new Map<string, number>();
let groundingCooldownUntil = 0;

function getOrderedModels(): string[] {
  const now = Date.now();
  const primaryCooling = (modelQuotaCooldownUntil.get(PRIMARY_MODEL) || 0) > now;
  const fallbackCooling = (modelQuotaCooldownUntil.get(FALLBACK_MODEL) || 0) > now;
  if (primaryCooling && !fallbackCooling) {
    return [FALLBACK_MODEL, PRIMARY_MODEL];
  }
  return [PRIMARY_MODEL, FALLBACK_MODEL];
}

// Server-only verified owner email (never exposed to frontend)
if (!process.env.ADMIN_EMAIL) {
  console.warn(
    '[Startup Config] ADMIN_EMAIL env var is not set; using owner fallback until configured in Settings > Secrets.'
  );
}
const ADMIN_EMAIL = (process.env.ADMIN_EMAIL || 'vasujindal2008@gmail.com')
  .trim()
  .toLowerCase();

// Load Firebase projectId for ID token verification (zero IAM needed for verifyIdToken)
let firebaseProjectId = '';
try {
  const cfgPath = path.resolve(process.cwd(), 'firebase-applet-config.json');
  if (fs.existsSync(cfgPath)) {
    const raw = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
    if (typeof raw?.projectId === 'string') {
      firebaseProjectId = raw.projectId;
    }
  }
} catch {
  firebaseProjectId = '';
}

const adminApp = firebaseProjectId
  ? getApps().length
    ? getApp()
    : initializeApp({ projectId: firebaseProjectId })
  : null;

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    const err = new Error('GEMINI_API_KEY is missing or still set to placeholder MY_GEMINI_API_KEY.');
    (err as Error & { status?: number }).status = 401;
    throw err;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// --- Error Classification & Logging ---
interface ClassifiedGeminiError {
  status: number | null;
  code: string;
  rawMessage: string;
  errorType: string;
  friendlyMessage: string;
  technicalDetails: string;
  isRetryable: boolean;
  isQuotaExhausted: boolean;
  allowModelFallback: boolean;
}

function classifyGeminiError(
  err: unknown,
  model: string,
  operation: string,
  quiet = false
): ClassifiedGeminiError {
  const errObj = err as { status?: unknown; statusCode?: unknown; code?: unknown; message?: unknown };
  const rawMessage = err instanceof Error ? err.message : String(err);

  let status: number | null =
    typeof errObj?.status === 'number'
      ? errObj.status
      : typeof errObj?.statusCode === 'number'
        ? errObj.statusCode
        : null;

  if (!status) {
    const match = rawMessage.match(/\b(400|401|403|404|429|500|502|503|504)\b/);
    if (match) {
      status = Number(match[1]);
    }
  }

  const code = typeof errObj?.code === 'string' ? errObj.code : '';
  const upperMsg = rawMessage.toUpperCase();

  if (!quiet) {
    console.info(
      `[Gemini Attempt] op=${operation} model=${model} status=${status ?? 'none'} code=${code || 'none'} msg=${rawMessage}`
    );
  }

  if (
    rawMessage.includes('GEMINI_API_KEY') ||
    status === 401 ||
    status === 403 ||
    upperMsg.includes('API_KEY_INVALID') ||
    upperMsg.includes('PERMISSION_DENIED') ||
    upperMsg.includes('UNAUTHENTICATED')
  ) {
    return {
      status: status || 401,
      code: code || 'AUTH_ERROR',
      rawMessage,
      errorType: `${status || 401} API Key / Auth Error`,
      friendlyMessage:
        'The server Gemini API key is missing, invalid, or unauthorized. Please check Settings > Secrets.',
      technicalDetails: `Type: API key / auth problem (HTTP ${status || 401}) | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: false,
      isQuotaExhausted: false,
      allowModelFallback: false,
    };
  }

  if (status === 400 || upperMsg.includes('INVALID_ARGUMENT')) {
    return {
      status: 400,
      code: code || 'BAD_REQUEST',
      rawMessage,
      errorType: '400 Bad Request',
      friendlyMessage:
        'The request could not be processed by Gemini (400 Bad Request). Please adjust your inputs and try again.',
      technicalDetails: `Type: 400 Bad Request | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: false,
      isQuotaExhausted: false,
      allowModelFallback: false,
    };
  }

  if (status === 404 || upperMsg.includes('NOT_FOUND')) {
    return {
      status: 404,
      code: code || 'NOT_FOUND',
      rawMessage,
      errorType: '404 Model Not Found',
      friendlyMessage: `Model "${model}" was not found or is unavailable right now.`,
      technicalDetails: `Type: 404 Model Not Found | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: false,
      isQuotaExhausted: false,
      allowModelFallback: true,
    };
  }

  if (status === 429 || upperMsg.includes('RESOURCE_EXHAUSTED') || upperMsg.includes('RATE_LIMIT')) {
    const isQuotaExhausted =
      upperMsg.includes('EXCEEDED YOUR CURRENT QUOTA') ||
      upperMsg.includes('CHECK YOUR PLAN AND BILLING') ||
      upperMsg.includes('QUOTA_LIMIT') ||
      upperMsg.includes('LIMIT: 0');

    return {
      status: 429,
      code: code || 'RESOURCE_EXHAUSTED',
      rawMessage,
      errorType: isQuotaExhausted ? '429 Quota Exhausted' : '429 Rate Limit',
      friendlyMessage: isQuotaExhausted
        ? 'Gemini API quota exceeded (429 RESOURCE_EXHAUSTED). On a free-tier key, your current quota has been reached — please wait a bit or select a billing-enabled API key in Settings > Secrets.'
        : 'Gemini rate limit reached (429). Please wait a few seconds and try again.',
      technicalDetails: `Type: ${isQuotaExhausted ? '429 Quota Exhausted' : '429 Rate Limit'} | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: !isQuotaExhausted,
      isQuotaExhausted,
      allowModelFallback: true,
    };
  }

  if (
    status === 503 ||
    upperMsg.includes('UNAVAILABLE') ||
    upperMsg.includes('OVERLOADED')
  ) {
    return {
      status: 503,
      code: code || 'UNAVAILABLE',
      rawMessage,
      errorType: '503 Overloaded',
      friendlyMessage:
        'The Gemini model is temporarily overloaded (503). Please try again in a moment.',
      technicalDetails: `Type: 503 Overloaded | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: true,
      isQuotaExhausted: false,
      allowModelFallback: true,
    };
  }

  if (upperMsg.includes('TIMEOUT') || code === 'ETIMEDOUT' || upperMsg.includes('ABORT')) {
    return {
      status: 504,
      code: 'TIMEOUT',
      rawMessage,
      errorType: 'Request Timeout',
      friendlyMessage:
        'The AI model took too long to respond and timed out. Please try again.',
      technicalDetails: `Type: Timeout | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: true,
      isQuotaExhausted: false,
      allowModelFallback: true,
    };
  }

  if (
    errObj instanceof SyntaxError ||
    upperMsg.includes('JSON') ||
    upperMsg.includes('TRUNCATED_OUTPUT') ||
    upperMsg.includes('BLOCKED_OUTPUT')
  ) {
    return {
      status: 502,
      code: 'MALFORMED_OUTPUT',
      rawMessage,
      errorType: '502 Incomplete or Invalid AI Output',
      friendlyMessage: `The AI response could not be parsed or was incomplete (${rawMessage}). Please try again.`,
      technicalDetails: `Type: Invalid/incomplete JSON output | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
      isRetryable: true,
      isQuotaExhausted: false,
      allowModelFallback: false,
    };
  }

  return {
    status,
    code: code || 'UPSTREAM_ERROR',
    rawMessage,
    errorType: status ? `HTTP ${status} Error` : 'Upstream Error',
    friendlyMessage: `Could not complete your request (${rawMessage}). Please try again.`,
    technicalDetails: `Type: ${status ? `HTTP ${status}` : 'Upstream Error'} | Model: ${model} | Operation: ${operation} | Message: ${rawMessage}`,
    isRetryable: status !== null && status >= 500,
    isQuotaExhausted: false,
    allowModelFallback: true,
  };
}

function inspectAndLogGeminiResponse(
  operation: string,
  model: string,
  response: {
    text?: string;
    candidates?: Array<{ finishReason?: unknown }>;
    usageMetadata?: {
      promptTokenCount?: number;
      candidatesTokenCount?: number;
      thoughtsTokenCount?: number;
      totalTokenCount?: number;
    };
  }
): string {
  const finishReason = String(response.candidates?.[0]?.finishReason || 'UNKNOWN');
  const usage = response.usageMetadata || {};
  console.log('[Gemini Response]', {
    operation,
    model,
    finishReason,
    promptTokens: usage.promptTokenCount ?? null,
    outputTokens: usage.candidatesTokenCount ?? null,
    thoughtsTokens: usage.thoughtsTokenCount ?? null,
    totalTokens: usage.totalTokenCount ?? null,
  });

  if (finishReason === 'MAX_TOKENS') {
    throw new Error(
      `TRUNCATED_OUTPUT: Reply stopped at MAX_TOKENS (outputTokens=${usage.candidatesTokenCount ?? '?'}, thoughtsTokens=${usage.thoughtsTokenCount ?? '?'}).`
    );
  }
  if (
    finishReason === 'SAFETY' ||
    finishReason === 'RECITATION' ||
    finishReason === 'PROHIBITED_CONTENT'
  ) {
    throw new Error(`BLOCKED_OUTPUT: Model stopped with finishReason=${finishReason}.`);
  }
  return finishReason;
}

function parseJsonResponse<T>(rawText: string | undefined, label: string): T {
  const cleaned = (rawText || '')
    .trim()
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!cleaned) {
    throw new Error(`TRUNCATED_OUTPUT: Empty response received for ${label}.`);
  }
  return JSON.parse(cleaned) as T;
}

function withTimeout<T>(
  runner: (signal: AbortSignal) => Promise<T>,
  timeoutMs: number,
  label: string
): Promise<T> {
  const controller = new AbortController();
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      controller.abort();
      const err = new Error(`TIMEOUT: ${label} exceeded ${Math.round(timeoutMs / 1000)}s`);
      (err as Error & { code?: string }).code = 'ETIMEDOUT';
      reject(err);
    }, timeoutMs);

    runner(controller.signal).then(
      (val) => {
        clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

function getModelConfigExtras(model: string): Record<string, unknown> {
  if (model === 'gemini-4-hydrogen') {
    return { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } };
  }
  if (model === 'gemini-3.1-flash-lite') {
    return { thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL } };
  }
  return {};
}

async function callGeminiWithResilience<T>(
  operation: string,
  fn: (model: string, signal: AbortSignal) => Promise<T>,
  onStatus?: (message: string) => void,
  timeoutMs = CALL_TIMEOUT_MS
): Promise<T> {
  const modelsToTry = getOrderedModels();
  let lastClassified: ClassifiedGeminiError | null = null;

  for (let mIdx = 0; mIdx < modelsToTry.length; mIdx++) {
    const model = modelsToTry[mIdx];
    const retrySchedule = mIdx === 0 ? RETRY_DELAYS_MS : [2500];

    if (mIdx > 0) {
      onStatus?.('Switching to backup Gemini model and retrying...');
    }

    let timeoutRetriedOnModel = false;
    let malformedRetriedOnModel = false;
    for (let attempt = 0; attempt <= retrySchedule.length; attempt++) {
      try {
        const result = await withTimeout(
          (signal) => fn(model, signal),
          timeoutMs,
          `${operation} (${model})`
        );
        modelQuotaCooldownUntil.delete(model);
        recordGeminiCallSuccess(model);
        return result;
      } catch (err) {
        const classified = classifyGeminiError(err, model, operation);
        lastClassified = classified;

        if (classified.isQuotaExhausted) {
          modelQuotaCooldownUntil.set(model, Date.now() + MODEL_QUOTA_COOLDOWN_MS);
        }

        // Never retry 400, 401, 403, 404, or hard quota exhaustion on the same model
        if (!classified.isRetryable) {
          recordGeminiCallFailure(operation, model, classified.errorType, classified.rawMessage);
          if (classified.allowModelFallback && mIdx < modelsToTry.length - 1) {
            break; // try alternate model immediately
          }
          console.error(`[Gemini Failure] ${classified.technicalDetails}`);
          const finalErr = new Error(classified.friendlyMessage) as Error & {
            technicalDetails?: string;
            httpStatus?: number;
          };
          finalErr.technicalDetails = classified.technicalDetails;
          finalErr.httpStatus = classified.status || 500;
          throw finalErr;
        }

        // If JSON parsing or completeness fails, retry ONCE on the active model, then surface the real error
        if (classified.code === 'MALFORMED_OUTPUT') {
          if (!malformedRetriedOnModel) {
            malformedRetriedOnModel = true;
            onStatus?.('Response was incomplete — retrying once...');
            await new Promise((r) => setTimeout(r, 800));
            continue;
          }
          recordGeminiCallFailure(operation, model, classified.errorType, classified.rawMessage);
          console.error(`[Gemini Failure] ${classified.technicalDetails}`);
          const parseErr = new Error(classified.friendlyMessage) as Error & {
            technicalDetails?: string;
            httpStatus?: number;
          };
          parseErr.technicalDetails = classified.technicalDetails;
          parseErr.httpStatus = classified.status || 502;
          throw parseErr;
        }

        // On timeout: immediately fall back to backup model if available; otherwise retry once on backup
        if (classified.code === 'TIMEOUT') {
          modelQuotaCooldownUntil.set(model, Date.now() + MODEL_QUOTA_COOLDOWN_MS);
          recordGeminiCallFailure(operation, model, classified.errorType, classified.rawMessage);
          if (mIdx < modelsToTry.length - 1) {
            onStatus?.('Primary model timed out — switching to fast backup model...');
            break;
          }
          if (!timeoutRetriedOnModel) {
            timeoutRetriedOnModel = true;
            onStatus?.('Taking longer than expected — retrying once...');
            await new Promise((r) => setTimeout(r, 1000));
            continue;
          }
          break;
        }

        // Retry transient 429 / 503 with 2s, 5s, 10s schedule
        if (attempt < retrySchedule.length) {
          const delayMs = retrySchedule[attempt];
          onStatus?.(`Still working, retrying in ${delayMs / 1000}s...`);
          await new Promise((r) => setTimeout(r, delayMs));
        } else {
          recordGeminiCallFailure(operation, model, classified.errorType, classified.rawMessage);
        }
      }
    }
  }

  console.error(
    `[Gemini Failure] ${lastClassified?.technicalDetails || `Operation ${operation} failed`}`
  );
  const fallbackErr = new Error(
    lastClassified?.friendlyMessage || 'Could not complete your request right now. Please try again.'
  ) as Error & {
    technicalDetails?: string;
    httpStatus?: number;
  };
  fallbackErr.technicalDetails = lastClassified?.technicalDetails || 'Unknown upstream error';
  fallbackErr.httpStatus = lastClassified?.status || 503;
  throw fallbackErr;
}

// --- Firebase Admin SDK ID Token Verification (Authorization: Bearer only) ---
interface VerifiedCaller {
  uid: string;
  email: string;
  emailVerified: boolean;
  name: string;
}

async function verifyDecodedFirebaseToken(authHeader?: string): Promise<VerifiedCaller | null> {
  if (!adminApp || !authHeader || !authHeader.startsWith('Bearer ')) {
    return null;
  }
  const token = authHeader.slice(7).trim();
  if (!token || token.length > 8192) {
    return null;
  }

  try {
    const decoded: DecodedIdToken = await getAuth(adminApp).verifyIdToken(token);
    if (!decoded?.uid) return null;
    return {
      uid: decoded.uid,
      email: typeof decoded.email === 'string' ? decoded.email : '',
      emailVerified: decoded.email_verified === true,
      name: typeof decoded.name === 'string' ? decoded.name : '',
    };
  } catch {
    return null;
  }
}

async function verifyFirebaseBearerToken(authHeader?: string): Promise<string | null> {
  const caller = await verifyDecodedFirebaseToken(authHeader);
  return caller ? caller.uid : null;
}

function isVerifiedAdminCaller(caller: VerifiedCaller | null): caller is VerifiedCaller {
  if (!caller || !caller.emailVerified || !caller.email || !ADMIN_EMAIL) {
    return false;
  }
  return caller.email.toLowerCase() === ADMIN_EMAIL;
}

interface AuthenticatedRequest extends Request {
  verifiedUser?: VerifiedCaller;
}

async function requireVerifiedUser(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): Promise<void> {
  const caller = req.verifiedUser ?? (await verifyDecodedFirebaseToken(req.headers.authorization));
  if (!caller) {
    res.status(401).json({ error: 'Sign in with Google is required.' });
    return;
  }
  if (!caller.emailVerified) {
    res.status(403).json({ error: 'Please verify your Google email address before continuing.' });
    return;
  }
  req.verifiedUser = caller;
  next();
}

async function requireAdmin(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): Promise<void> {
  const caller = req.verifiedUser ?? (await verifyDecodedFirebaseToken(req.headers.authorization));
  if (!caller) {
    res.status(401).json({ error: 'Authentication required.' });
    return;
  }
  if (!isVerifiedAdminCaller(caller)) {
    res.status(403).json({ error: 'Access denied' });
    return;
  }
  req.verifiedUser = caller;
  next();
}

async function enforceOperationalAccess(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): Promise<void> {
  const caller = req.verifiedUser ?? (await verifyDecodedFirebaseToken(req.headers.authorization));
  if (caller) {
    req.verifiedUser = caller;
    touchUserRecord(caller.uid, caller.email, caller.name);
  }

  if (isMaintenanceModeEnabled() && !isVerifiedAdminCaller(caller)) {
    res.status(503).json({
      error: 'ReelPlan is temporarily under maintenance. Please check back shortly.',
    });
    return;
  }

  if (caller && isUserBlocked(caller.uid) && !isVerifiedAdminCaller(caller)) {
    res.status(403).json({
      error: 'Your account has been suspended. Please contact support.',
    });
    return;
  }

  next();
}

// --- Per-User Sliding Window Rate Limiter ---
const rateLimitStore = new Map<string, number[]>();

function checkRateLimit(
  key: string,
  maxRequests: number,
  windowMs: number
): { allowed: boolean; retryAfterSec: number } {
  const now = Date.now();
  const cutoff = now - windowMs;
  const timestamps = (rateLimitStore.get(key) || []).filter((ts) => ts > cutoff);

  if (timestamps.length >= maxRequests) {
    const oldest = timestamps[0];
    const retryAfterSec = Math.max(1, Math.ceil((oldest + windowMs - now) / 1000));
    rateLimitStore.set(key, timestamps);
    return { allowed: false, retryAfterSec };
  }

  timestamps.push(now);
  rateLimitStore.set(key, timestamps);

  if (rateLimitStore.size > 5000) {
    for (const [k, list] of rateLimitStore.entries()) {
      if (list.length === 0 || list[list.length - 1] <= cutoff) {
        rateLimitStore.delete(k);
      }
    }
  }

  return { allowed: true, retryAfterSec: 0 };
}

function getClientIp(req: Request): string {
  return req.ip || req.socket?.remoteAddress || 'unknown';
}

function asRecord(raw: unknown): Record<string, unknown> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {};
  }
  return raw as Record<string, unknown>;
}

// --- Input Sanitization & Validation ---
function sanitizeText(raw: unknown, maxLength: number): string {
  if (typeof raw !== 'string') return '';
  return raw
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
    .trim()
    .slice(0, maxLength);
}

const VALID_GOALS = new Set<CreatorGoal>([
  'grow_followers',
  'get_views',
  'sell_product',
  'personal_brand',
]);
const VALID_LANGUAGES = new Set<PlanLanguage>(['English', 'Hindi', 'Hinglish']);
const VALID_TONES = new Set<PlanTone>([
  'funny',
  'educational',
  'motivational',
  'storytelling',
  'calm',
]);
const VALID_FACE = new Set<FaceOnCamera>(['yes', 'no', 'sometimes']);
const VALID_GEAR = new Set<GearLevel>(['phone_only', 'phone_tripod', 'full_setup']);

function sanitizePastPostsList(rawList: unknown): PastPostEntry[] {
  if (!Array.isArray(rawList)) return [];
  const entries: PastPostEntry[] = [];
  for (const item of rawList.slice(0, FIELD_LIMITS.pastPostsCountMax)) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const text = sanitizeText(rec.text, FIELD_LIMITS.pastPostItemMax);
    if (!text) continue;
    entries.push({
      text,
      didBest: Boolean(rec.didBest),
    });
  }
  return entries;
}

function sanitizeVoiceProfile(raw: unknown): CreatorVoiceProfile | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const r = raw as Record<string, unknown>;
  const tone = sanitizeText(r.tone, FIELD_LIMITS.voiceFieldMax);
  const sentenceLength = sanitizeText(r.sentenceLength, FIELD_LIMITS.voiceFieldMax);
  const slangAndPhrases = sanitizeText(r.slangAndPhrases, FIELD_LIMITS.voiceFieldMax);
  const favoriteHookStyles = sanitizeText(r.favoriteHookStyles, FIELD_LIMITS.voiceFieldMax);
  const topPerformingTopics = sanitizeText(r.topPerformingTopics, FIELD_LIMITS.voiceFieldMax);
  const summary = sanitizeText(r.summary, FIELD_LIMITS.voiceFieldMax);

  if (!tone && !sentenceLength && !slangAndPhrases && !favoriteHookStyles && !summary) {
    return undefined;
  }

  return {
    hasPastPosts: Boolean(r.hasPastPosts),
    tone: tone || 'Conversational',
    sentenceLength: sentenceLength || 'Short, punchy sentences',
    slangAndPhrases: slangAndPhrases || 'Natural everyday phrasing',
    favoriteHookStyles: favoriteHookStyles || 'Direct question or bold claim',
    topPerformingTopics: topPerformingTopics || 'Practical niche tips',
    summary: summary || 'Matched to your creator tone.',
  };
}

function sanitizePreviousResults(raw: unknown): PreviousResultItem[] {
  if (!Array.isArray(raw)) return [];
  const items: PreviousResultItem[] = [];
  for (const entry of raw.slice(0, 14)) {
    if (!entry || typeof entry !== 'object') continue;
    const e = entry as Record<string, unknown>;
    const views = Math.max(0, Math.min(FIELD_LIMITS.maxMetricValue, Math.floor(Number(e.views) || 0)));
    const saves = Math.max(0, Math.min(FIELD_LIMITS.maxMetricValue, Math.floor(Number(e.saves) || 0)));
    const shares = Math.max(0, Math.min(FIELD_LIMITS.maxMetricValue, Math.floor(Number(e.shares) || 0)));
    if (views === 0 && saves === 0 && shares === 0) continue;
    items.push({
      theme: sanitizeText(e.theme, 120),
      format: sanitizeText(e.format, 50),
      idea: sanitizeText(e.idea, 200),
      views,
      saves,
      shares,
    });
  }
  return items;
}

function validatePlanInput(
  body: unknown
): { ok: true; input: PlanInput } | { ok: false; error: string } {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Invalid request payload.' };
  }
  const b = body as Record<string, unknown>;

  const niche = sanitizeText(b.niche, FIELD_LIMITS.nicheMax);
  if (niche.length < FIELD_LIMITS.nicheMin) {
    return { ok: false, error: 'Please enter your niche (at least 2 characters).' };
  }

  const targetAudience = sanitizeText(b.targetAudience, FIELD_LIMITS.audienceMax);
  if (targetAudience.length < FIELD_LIMITS.audienceMin) {
    return { ok: false, error: 'Please describe your target audience (at least 2 characters).' };
  }

  const goal = b.goal as CreatorGoal;
  if (!VALID_GOALS.has(goal)) {
    return { ok: false, error: 'Please choose a valid creator goal.' };
  }

  const language = b.language as PlanLanguage;
  if (!VALID_LANGUAGES.has(language)) {
    return { ok: false, error: 'Please select English, Hindi, or Hinglish.' };
  }

  const regionalNote = sanitizeText(b.regionalNote, FIELD_LIMITS.regionalNoteMax);

  const tone = b.tone as PlanTone;
  if (!VALID_TONES.has(tone)) {
    return { ok: false, error: 'Please choose a valid tone.' };
  }

  const postsPerWeek = Number(b.postsPerWeek);
  if (!Number.isInteger(postsPerWeek) || postsPerWeek < 3 || postsPerWeek > 7) {
    return { ok: false, error: 'Posts per week must be between 3 and 7.' };
  }

  const faceOnCamera = b.faceOnCamera as FaceOnCamera;
  if (!VALID_FACE.has(faceOnCamera)) {
    return { ok: false, error: 'Please select your face-on-camera preference.' };
  }

  const gear = b.gear as GearLevel;
  if (!VALID_GEAR.has(gear)) {
    return { ok: false, error: 'Please select your filming gear.' };
  }

  const pastPostsList = sanitizePastPostsList(b.pastPostsList);
  const pastPostsFromList = pastPostsList
    .map((p, idx) => `Post ${idx + 1}${p.didBest ? ' [DID BEST]' : ''}: ${p.text}`)
    .join('\n\n')
    .slice(0, FIELD_LIMITS.pastPostsMax);
  const pastPosts = pastPostsFromList || sanitizeText(b.pastPosts, FIELD_LIMITS.pastPostsMax);
  const bestPostsNote = sanitizeText(b.bestPostsNote, FIELD_LIMITS.bestPostsNoteMax);

  return {
    ok: true,
    input: {
      niche,
      targetAudience,
      goal,
      language,
      regionalNote,
      tone,
      postsPerWeek,
      faceOnCamera,
      gear,
      pastPostsList,
      pastPosts,
      bestPostsNote,
    },
  };
}

function sanitizeInsightsData(raw: unknown): InstagramInsightsData | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const r = raw as Record<string, unknown>;
  const rawReels = Array.isArray(r.reels) ? r.reels.slice(0, 30) : [];
  const reels: ExtractedReelRow[] = rawReels
    .map((item, idx) => {
      if (!item || typeof item !== 'object') return null;
      const it = item as Record<string, unknown>;
      return {
        id: sanitizeText(it.id, 60) || `reel_${idx + 1}`,
        topicOrSnippet: sanitizeText(it.topicOrSnippet, 180) || 'unclear',
        format: sanitizeText(it.format, 50) || 'unclear',
        date: sanitizeText(it.date, 40) || 'unclear',
        views: sanitizeText(it.views, 30) || 'unclear',
        likes: sanitizeText(it.likes, 30) || 'unclear',
        comments: sanitizeText(it.comments, 30) || 'unclear',
        saves: sanitizeText(it.saves, 30) || 'unclear',
        shares: sanitizeText(it.shares, 30) || 'unclear',
        watchTime: sanitizeText(it.watchTime, 40) || 'unclear',
      };
    })
    .filter((row): row is ExtractedReelRow => row !== null);

  return {
    followerCount: sanitizeText(r.followerCount, 40) || 'unclear',
    audienceAge: sanitizeText(r.audienceAge, 120) || 'unclear',
    audienceLocation: sanitizeText(r.audienceLocation, 120) || 'unclear',
    activeTimes: sanitizeText(r.activeTimes, 120) || 'unclear',
    reels,
    manualNotes: sanitizeText(r.manualNotes, 500) || undefined,
    confirmed: Boolean(r.confirmed),
  };
}

function sanitizeInsightsSummaryInput(raw: unknown): InsightsSummary | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const r = raw as Record<string, unknown>;
  if (!r.hasData && !r.summary) return undefined;
  return {
    hasData: Boolean(r.hasData),
    totalPostsAnalyzed: Math.max(0, Math.min(100, Math.floor(Number(r.totalPostsAnalyzed) || 0))),
    fewerThanThreePosts: Boolean(r.fewerThanThreePosts),
    bestFormatsAndTopics: sanitizeText(r.bestFormatsAndTopics, FIELD_LIMITS.insightsFieldMax),
    weakestFormatsAndTopics: sanitizeText(r.weakestFormatsAndTopics, FIELD_LIMITS.insightsFieldMax),
    strongestHookStyles: sanitizeText(r.strongestHookStyles, FIELD_LIMITS.insightsFieldMax),
    bestPostingTimes: sanitizeText(r.bestPostingTimes, FIELD_LIMITS.insightsFieldMax),
    audienceWantsMoreOf: sanitizeText(r.audienceWantsMoreOf, FIELD_LIMITS.insightsFieldMax),
    summary: sanitizeText(r.summary, FIELD_LIMITS.insightsFieldMax),
  };
}

// --- Structured Output Schemas ---
const screenshotExtractionSchema = {
  type: Type.OBJECT,
  properties: {
    isReadableInstagramInsights: {
      type: Type.BOOLEAN,
      description:
        'True if this image is a readable Instagram Insights, Reels stats, or creator profile/audience screen. False if blurry, blank, or unrelated.',
    },
    unreadableReason: {
      type: Type.STRING,
      description:
        'Short explanation if isReadableInstagramInsights is false, otherwise empty string.',
    },
    followerCount: {
      type: Type.STRING,
      description: 'Follower count if clearly shown, else "unclear".',
    },
    audienceAge: {
      type: Type.STRING,
      description: 'Audience age breakdown if clearly shown, else "unclear".',
    },
    audienceLocation: {
      type: Type.STRING,
      description: 'Top audience cities/countries if clearly shown, else "unclear".',
    },
    activeTimes: {
      type: Type.STRING,
      description: 'Most active hours/days if clearly shown, else "unclear".',
    },
    reels: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          topicOrSnippet: { type: Type.STRING },
          format: { type: Type.STRING },
          date: { type: Type.STRING },
          views: { type: Type.STRING },
          likes: { type: Type.STRING },
          comments: { type: Type.STRING },
          saves: { type: Type.STRING },
          shares: { type: Type.STRING },
          watchTime: { type: Type.STRING },
        },
        required: [
          'topicOrSnippet',
          'format',
          'date',
          'views',
          'likes',
          'comments',
          'saves',
          'shares',
          'watchTime',
        ],
      },
      description:
        'All visible Reels/posts on this screenshot. Use "unclear" for any metric not clearly visible.',
    },
  },
  required: [
    'isReadableInstagramInsights',
    'unreadableReason',
    'followerCount',
    'audienceAge',
    'audienceLocation',
    'activeTimes',
    'reels',
  ],
};

const insightsSummarySchema = {
  type: Type.OBJECT,
  properties: {
    bestFormatsAndTopics: { type: Type.STRING },
    weakestFormatsAndTopics: { type: Type.STRING },
    strongestHookStyles: { type: Type.STRING },
    bestPostingTimes: { type: Type.STRING },
    audienceWantsMoreOf: { type: Type.STRING },
    summary: { type: Type.STRING },
  },
  required: [
    'bestFormatsAndTopics',
    'weakestFormatsAndTopics',
    'strongestHookStyles',
    'bestPostingTimes',
    'audienceWantsMoreOf',
    'summary',
  ],
};

const voiceProfileSchema = {
  type: Type.OBJECT,
  properties: {
    tone: {
      type: Type.STRING,
      description: 'Short description of their natural tone.',
    },
    sentenceLength: {
      type: Type.STRING,
      description: 'Typical sentence rhythm and pacing.',
    },
    slangAndPhrases: {
      type: Type.STRING,
      description: 'Recurring slang, Hinglish expressions, or catchphrases.',
    },
    favoriteHookStyles: {
      type: Type.STRING,
      description: 'How they usually open Reels.',
    },
    topPerformingTopics: {
      type: Type.STRING,
      description: 'Topics or angles from the posts marked DID BEST or strong Insights.',
    },
    summary: {
      type: Type.STRING,
      description: 'One friendly 1–2 sentence summary of their creator voice.',
    },
  },
  required: [
    'tone',
    'sentenceLength',
    'slangAndPhrases',
    'favoriteHookStyles',
    'topPerformingTopics',
    'summary',
  ],
};

const scriptSectionSchema = {
  type: Type.OBJECT,
  properties: {
    timestamp: {
      type: Type.STRING,
      description: 'Time range, e.g. "0:00–0:03", "0:03–0:10", "0:10–0:32", or "0:32–0:40".',
    },
    label: {
      type: Type.STRING,
      description: 'One of: "Hook", "Setup", "Main content", "Call to action".',
    },
    spoken: {
      type: Type.STRING,
      description: 'Exact word-for-word spoken line(s) for this section in the chosen language.',
    },
    onScreenText: {
      type: Type.STRING,
      description: 'Short on-screen text shown during this section in the chosen language.',
    },
    camera: {
      type: Type.STRING,
      description: 'What the camera shows during this section, matching faceOnCamera and gear.',
    },
  },
  required: ['timestamp', 'label', 'spoken', 'onScreenText', 'camera'],
};

const howToFilmItSchema = {
  type: Type.OBJECT,
  properties: {
    framing: {
      type: Type.STRING,
      description: 'One easy, plain-worded framing tip (no jargon).',
    },
    lighting: {
      type: Type.STRING,
      description: 'One simple lighting tip (no jargon).',
    },
    pacing: {
      type: Type.STRING,
      description: 'One simple pacing tip (no jargon).',
    },
  },
  required: ['framing', 'lighting', 'pacing'],
};

const dayItemSchema = {
  type: Type.OBJECT,
  properties: {
    dayNumber: { type: Type.INTEGER },
    dayLabel: { type: Type.STRING },
    theme: { type: Type.STRING },
    format: { type: Type.STRING },
    estimatedDuration: {
      type: Type.STRING,
      description: '20–40s target Reel duration, e.g. "28s" or "30–35s".',
    },
    timeToMake: { type: Type.STRING },
    idea: { type: Type.STRING },
    hook: { type: Type.STRING },
    alternativeHooks: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
    },
    scriptSections: {
      type: Type.ARRAY,
      items: scriptSectionSchema,
      description:
        'Exactly 4 structured timestamped sections covering the full 80–130 word spoken script: Hook (0:00–0:03), Setup, Main content, and Call to action.',
    },
    shotList: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
    },
    onScreenText: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
    },
    caption: {
      type: Type.STRING,
      description: 'Short, engaging Instagram Reel caption + CTA in the chosen language.',
    },
    hashtags: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: 'Exactly 5 relevant Instagram hashtags.',
    },
    audioSuggestion: { type: Type.STRING },
    whyThisWorks: {
      type: Type.STRING,
      description: 'One short line in plain, simple words explaining why this hook works. No jargon.',
    },
    howToFilmIt: howToFilmItSchema,
    whyThisBasedOnData: {
      type: Type.STRING,
      description:
        'One short sentence explaining why this fits based on the creator Insights or logged results; empty string if no data was provided.',
    },
  },
  required: [
    'dayNumber',
    'dayLabel',
    'theme',
    'format',
    'estimatedDuration',
    'timeToMake',
    'idea',
    'hook',
    'alternativeHooks',
    'scriptSections',
    'shotList',
    'onScreenText',
    'caption',
    'hashtags',
    'audioSuggestion',
    'whyThisWorks',
    'howToFilmIt',
    'whyThisBasedOnData',
  ],
};

const coachResultSchema = {
  type: Type.OBJECT,
  properties: {
    score: {
      type: Type.INTEGER,
      description: 'Whole-number score from 1 to 10 rating hook strength, clarity, and pacing.',
    },
    verdict: {
      type: Type.STRING,
      description: 'One short, plain sentence summarizing why it received this score.',
    },
    strengths: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '1 to 3 concise points on what is good in the draft (first item is the #1 strength).',
    },
    fixes: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: '1 to 3 concise, specific fixes to make it stronger (first item is the #1 fix).',
    },
    rewrittenVersion: {
      type: Type.STRING,
      description: 'A stronger, ready-to-record rewritten version in the same language.',
    },
  },
  required: ['score', 'verdict', 'strengths', 'fixes', 'rewrittenVersion'],
};

const batchPlanWithSummarySchema = {
  type: Type.OBJECT,
  properties: {
    planSummary: { type: Type.STRING },
    lastWeekSummary: { type: Type.STRING },
    days: {
      type: Type.ARRAY,
      items: dayItemSchema,
    },
  },
  required: ['planSummary', 'lastWeekSummary', 'days'],
};

const batchDaysOnlySchema = {
  type: Type.OBJECT,
  properties: {
    days: {
      type: Type.ARRAY,
      items: dayItemSchema,
    },
  },
  required: ['days'],
};

const ALLOWED_FORMATS: ReelFormat[] = [
  'Talking Head',
  'Tutorial',
  'Myth-Busting',
  'Storytelling',
  'Listicle',
  'Behind the Scenes',
];

const FACELESS_FORMATS: ReelFormat[] = [
  'Tutorial',
  'Myth-Busting',
  'Storytelling',
  'Listicle',
  'Behind the Scenes',
];

function formatScriptFromSections(sections: ScriptSection[]): string {
  return sections
    .map(
      (s) =>
        `[${s.timestamp}] ${s.label}\nSpoken: "${s.spoken}"\nOn-screen: ${s.onScreenText}\nCamera: ${s.camera}`
    )
    .join('\n\n');
}

function normalizeDay(
  raw: Partial<ReelDayPlan>,
  fallbackNumber: number,
  faceOnCamera: FaceOnCamera,
  fallbackDayLabel?: string,
  requireCompleteScript = false
): ReelDayPlan {
  const pool = faceOnCamera === 'no' ? FACELESS_FORMATS : ALLOWED_FORMATS;
  const fmt = pool.includes(raw.format as ReelFormat)
    ? (raw.format as ReelFormat)
    : pool[(fallbackNumber - 1) % pool.length];

  const altHooks = Array.isArray(raw.alternativeHooks)
    ? raw.alternativeHooks.map((h) => String(h).trim()).filter(Boolean).slice(0, 3)
    : [];
  while (altHooks.length < 3) {
    altHooks.push(raw.hook ? String(raw.hook).trim() : 'Wait for the last point — most people miss this.');
  }

  const defaultTimestamps = ['0:00–0:03', '0:03–0:10', '0:10–0:32', '0:32–0:40'];
  const defaultLabels = ['Hook', 'Setup', 'Main content', 'Call to action'];
  const scriptSections: ScriptSection[] = Array.isArray(raw.scriptSections)
    ? raw.scriptSections
        .slice(0, 4)
        .map((sec, idx) => ({
          timestamp:
            sanitizeText((sec as Partial<ScriptSection>)?.timestamp, 24) ||
            defaultTimestamps[idx] ||
            '0:10–0:30',
          label:
            sanitizeText((sec as Partial<ScriptSection>)?.label, 40) ||
            defaultLabels[idx] ||
            'Section',
          spoken: sanitizeText((sec as Partial<ScriptSection>)?.spoken, 1400),
          onScreenText: sanitizeText((sec as Partial<ScriptSection>)?.onScreenText, 240),
          camera: sanitizeText((sec as Partial<ScriptSection>)?.camera, 300),
        }))
        .filter((s) => s.spoken || s.onScreenText || s.camera)
    : [];

  if (requireCompleteScript) {
    if (scriptSections.length < 4) {
      throw new Error(
        `TRUNCATED_OUTPUT: Day ${fallbackNumber} returned only ${scriptSections.length}/4 script sections (needs Hook, Setup, Main content, Call to action).`
      );
    }
    const missingSpokenIdx = scriptSections.findIndex((s) => s.spoken.trim().length < 8);
    if (missingSpokenIdx !== -1) {
      throw new Error(
        `TRUNCATED_OUTPUT: Day ${fallbackNumber} section "${scriptSections[missingSpokenIdx].label}" is missing exact spoken lines.`
      );
    }
    const totalWords = scriptSections
      .map((s) => s.spoken)
      .join(' ')
      .trim()
      .split(/\s+/)
      .filter(Boolean).length;
    if (totalWords < 40) {
      throw new Error(
        `TRUNCATED_OUTPUT: Day ${fallbackNumber} spoken script is too short (${totalWords} words); full word-for-word lines are required.`
      );
    }
  }

  const rawScript = String(raw.script || '').trim();
  const script =
    scriptSections.length > 0
      ? formatScriptFromSections(scriptSections)
      : rawScript;

  const shots = Array.isArray(raw.shotList)
    ? raw.shotList.map((s) => String(s).trim()).filter(Boolean).slice(0, 6)
    : [];
  if (shots.length === 0) {
    shots.push(
      faceOnCamera === 'no'
        ? 'Opening hands-only or B-roll frame with bold on-screen text in the first 3 seconds.'
        : 'Opening medium frame establishing the topic in the first 3 seconds.'
    );
    shots.push('Close-up detail B-roll demonstrating the main step.');
    shots.push('Closing visual frame with clear takeaway.');
  }

  const onScreen = Array.isArray(raw.onScreenText)
    ? raw.onScreenText.map((t) => String(t).trim()).filter(Boolean).slice(0, 6)
    : [];

  const fallbackHashtags = [
    '#InstagramReels',
    '#ReelsTips',
    '#ContentCreator',
    '#ReelsStrategy',
    '#CreatorTips',
  ];
  const rawTags = Array.isArray(raw.hashtags)
    ? raw.hashtags
        .map((t) => String(t).trim().replace(/\s+/g, ''))
        .filter(Boolean)
        .map((t) => (t.startsWith('#') ? t : `#${t}`))
    : [];
  const dedupedTags: string[] = [];
  for (const tag of rawTags) {
    if (!dedupedTags.some((existing) => existing.toLowerCase() === tag.toLowerCase())) {
      dedupedTags.push(tag);
    }
    if (dedupedTags.length >= 5) break;
  }
  for (const fb of fallbackHashtags) {
    if (dedupedTags.length >= 5) break;
    if (!dedupedTags.some((existing) => existing.toLowerCase() === fb.toLowerCase())) {
      dedupedTags.push(fb);
    }
  }

  const rawFilm = (raw.howToFilmIt && typeof raw.howToFilmIt === 'object'
    ? raw.howToFilmIt
    : {}) as Partial<{ framing: string; lighting: string; pacing: string }>;
  const howToFilmIt = {
    framing:
      sanitizeText(rawFilm.framing, 240) ||
      (faceOnCamera === 'no'
        ? 'Rest your phone steady at desk height so the main action fills the middle of the screen.'
        : 'Hold the phone at eye level and leave a little space above your head for text.'),
    lighting:
      sanitizeText(rawFilm.lighting, 240) ||
      'Face a bright window so light hits your subject evenly without dark shadows.',
    pacing:
      sanitizeText(rawFilm.pacing, 240) ||
      'Speak clearly and cut out silent pauses between sentences.',
  };

  return {
    dayNumber: Number(raw.dayNumber) || fallbackNumber,
    dayLabel: String(raw.dayLabel || fallbackDayLabel || `Day ${fallbackNumber}`),
    theme: String(raw.theme || 'Core Niche Breakdown'),
    format: fmt,
    estimatedDuration: String(raw.estimatedDuration || '25–35s'),
    timeToMake: String(raw.timeToMake || '~25 mins (12m film, 13m edit)'),
    idea: String(raw.idea || ''),
    hook: String(raw.hook || scriptSections[0]?.spoken || ''),
    alternativeHooks: altHooks,
    script,
    scriptSections: scriptSections.length > 0 ? scriptSections : undefined,
    shotList: shots,
    onScreenText: onScreen,
    caption: String(raw.caption || ''),
    hashtags: dedupedTags.slice(0, 5),
    audioSuggestion: String(raw.audioSuggestion || 'Voiceover with soft ambient background'),
    whyThisWorks:
      sanitizeText(raw.whyThisWorks, 220) ||
      'It calls out a real problem right away so the right viewers stop scrolling.',
    whyThisBasedOnData: raw.whyThisBasedOnData
      ? sanitizeText(raw.whyThisBasedOnData, 280)
      : undefined,
    howToFilmIt,
  };
}

function getLanguageGuidelines(language: PlanLanguage, regionalNote?: string): string {
  const regional = regionalNote ? ` Regional/dialect flavor: "${regionalNote}".` : '';
  if (language === 'Hinglish') {
    return `LANGUAGE = HINGLISH (Romanized Hindi + English).${regional}
Write hooks, alternative hooks, scripts, on-screen text, and captions the exact way young Indian creators naturally speak on Instagram Reels: casual, short punchy sentences, natural everyday Hindi-English mix and relatable slang (e.g. "bhai", "yaar", "sach batau?", "ek minute ruk", "literally", "scene ye hai", "matlab", "simple si baat hai" — tailored to the tone & regional note). NEVER write stiff, formal, or textbook-translated Hindi.`;
  }
  if (language === 'Hindi') {
    return `LANGUAGE = HINDI (Devanagari script).${regional}
Write hooks, alternative hooks, scripts, on-screen text, and captions in natural, spoken everyday Hindi in Devanagari — the way real Indian creators talk to friends on camera. Short sentences, natural conversational phrasing. NEVER write stiff, formal, or textbook Shuddh Hindi.`;
  }
  return `LANGUAGE = ENGLISH.${regional}
Write hooks, alternative hooks, scripts, on-screen text, and captions in natural, crisp, spoken English matching the tone and regional flavor.`;
}

function getCameraAndGearRules(faceOnCamera: FaceOnCamera, gear: GearLevel): string {
  const faceRule =
    faceOnCamera === 'no'
      ? `FACE ON CAMERA = NO (STRICT FACELESS ONLY):
- NEVER use the "Talking Head" format.
- NEVER suggest talking-to-camera shots, selfie angles, or facial expressions in the script or shotList.
- Use ONLY voiceover, text-on-screen, screen recordings, hands-only demos, POV shots, workspace/product close-ups, or B-roll montages.`
      : faceOnCamera === 'sometimes'
        ? `FACE ON CAMERA = SOMETIMES:
- Mix quick face-to-camera hooks/outros with B-roll, hands-on demos, or text-over-footage.`
        : `FACE ON CAMERA = YES:
- Creator is comfortable on camera; combine engaging talking-head delivery with cutaways or demos.`;

  const gearRule =
    gear === 'phone_only'
      ? `GEAR = PHONE ONLY:
- Shot lists MUST work purely handheld or leaning the phone on everyday objects (books, mug, shelf, window sill) in natural light.
- NEVER suggest a tripod, ring light, gimbal, studio mic, or multi-camera setup.`
      : gear === 'phone_tripod'
        ? `GEAR = PHONE + TRIPOD:
- Shot lists can use static locked-off eye-level or desk/overhead tripod angles, clean jump cuts, and hands-free demos.
- NEVER suggest ring lights, softbox rigs, external cinema lenses, or gimbals.`
        : `GEAR = FULL SETUP:
- Shot lists can include purposeful key lighting, crisp external mic audio cues, and clean A-roll + B-roll cutaways.`;

  return `${faceRule}\n\n${gearRule}`;
}

const SYSTEM_RULES = `You are an Instagram Reels content strategist. Follow every rule strictly:
1. PLATFORM SCOPE: Instagram Reels ONLY. Never mention TikTok, YouTube Shorts, or any other short-form platform.
2. HONESTY RULES: Never claim to "beat", "hack", or "know" the Instagram algorithm. Never promise guaranteed views, viral reach, or follower numbers. Frame explanations honestly around viewer attention, clarity, curiosity gaps, and formats that are working in the niche or based on the creator's own logged results.
3. AUDIO RULES: NEVER invent specific song names, track titles, or artist names. Only suggest general audio types such as "Original camera audio", "Voiceover with soft ambient background", or "Trending-style upbeat instrumental".
4. FORMAT & LANGUAGE STRICTNESS: Hooks, alternative hooks, scripts, on-screen text, and captions MUST ALL strictly follow the chosen language, regional note, and Creator Voice Profile.
5. PRODUCTION REALISM: Strictly respect faceOnCamera and gear constraints in every shotList and timeToMake estimate.`;

function isSafeHttpUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

// --- 30-Min In-Memory Caches (Trends, Voice Profile, Insights Summary) ---
const trendCache = new Map<
  string,
  { brief: string; sources: TrendSource[]; expiresAt: number }
>();
const voiceCache = new Map<
  string,
  { voiceProfile: CreatorVoiceProfile; expiresAt: number }
>();
const insightsCache = new Map<
  string,
  { insightsSummary: InsightsSummary; expiresAt: number }
>();

function hashCacheKey(parts: unknown): string {
  return crypto.createHash('sha256').update(JSON.stringify(parts)).digest('hex');
}

function detectImageMagicMime(buf: Buffer): 'image/png' | 'image/jpeg' | 'image/webp' | null {
  if (buf.length < 12) return null;
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return 'image/png';
  }
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    buf[0] === 0x52 &&
    buf[1] === 0x49 &&
    buf[2] === 0x46 &&
    buf[3] === 0x46 &&
    buf[8] === 0x57 &&
    buf[9] === 0x45 &&
    buf[10] === 0x42 &&
    buf[11] === 0x50
  ) {
    return 'image/webp';
  }
  return null;
}

async function researchNicheTrendsGraceful(
  ai: GoogleGenAI,
  input: PlanInput,
  skipGrounding = false
): Promise<{ brief: string; sources: TrendSource[]; trendNotice?: string }> {
  if (skipGrounding) {
    return {
      brief: '',
      sources: [],
      trendNotice: 'Trend research skipped to speed up your plan.',
    };
  }

  const cacheKey = `${input.niche.toLowerCase()}|${input.targetAudience.toLowerCase()}|${input.regionalNote.toLowerCase()}`;
  const cached = trendCache.get(cacheKey);
  if (cached && Date.now() < cached.expiresAt) {
    return { brief: cached.brief, sources: cached.sources };
  }

  if (Date.now() < groundingCooldownUntil) {
    return {
      brief: '',
      sources: [],
      trendNotice:
        'Live trend search skipped briefly to preserve API quota; plan generated directly from niche strategy.',
    };
  }

  const prompt = `Search for current Instagram Reels formats, topics, hooks, and audience questions trending in "${input.niche}" for "${input.targetAudience}"${
    input.regionalNote ? ` (${input.regionalNote})` : ''
  }. Give 4 concise bullet points (Instagram Reels only).`;

  const now = Date.now();
  const modelsToTry = getOrderedModels().filter(
    (m) => (modelQuotaCooldownUntil.get(m) || 0) <= now
  );
  if (modelsToTry.length === 0) {
    groundingCooldownUntil = now + GROUNDING_QUOTA_COOLDOWN_MS;
    return {
      brief: '',
      sources: [],
      trendNotice:
        'Live trend search skipped briefly to preserve API quota; plan generated directly from niche strategy.',
    };
  }
  let lastClassified: ClassifiedGeminiError | null = null;

  for (const trendModel of modelsToTry) {
    try {
      const response = await withTimeout(
        (signal) =>
          ai.models.generateContent({
            model: trendModel,
            contents: prompt,
            config: {
              abortSignal: signal,
              tools: [{ googleSearch: {} }],
              ...getModelConfigExtras(trendModel),
              systemInstruction:
                'Research current Instagram Reels topics using Google Search. Never mention TikTok or YouTube Shorts. Be concise.',
            },
          }),
        TREND_TIMEOUT_MS,
        `researchNicheTrends (${trendModel})`
      );
      console.log('[Gemini Response]', {
        operation: 'researchNicheTrends',
        model: trendModel,
        finishReason: String(response.candidates?.[0]?.finishReason || 'UNKNOWN'),
        outputTokens: response.usageMetadata?.candidatesTokenCount ?? null,
      });

      const brief = (response.text || '').trim().slice(0, 1600);
      const rawChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
      const seenUrls = new Set<string>();
      const sources: TrendSource[] = [];

      for (const chunk of rawChunks) {
        const web = chunk?.web;
        if (!web?.uri || !isSafeHttpUrl(web.uri)) continue;
        if (seenUrls.has(web.uri)) continue;
        seenUrls.add(web.uri);
        sources.push({
          title: sanitizeText(web.title || new URL(web.uri).hostname, 120) || 'Web Source',
          url: web.uri,
          snippet: '',
        });
        if (sources.length >= 6) break;
      }

      if (brief || sources.length > 0) {
        trendCache.set(cacheKey, {
          brief,
          sources,
          expiresAt: Date.now() + 30 * 60 * 1000,
        });
      }

      return { brief, sources };
    } catch (err) {
      const classified = classifyGeminiError(err, trendModel, 'researchNicheTrends', true);
      lastClassified = classified;
      if (classified.isQuotaExhausted || classified.status === 429) {
        modelQuotaCooldownUntil.set(trendModel, Date.now() + MODEL_QUOTA_COOLDOWN_MS);
        continue;
      }
      if (classified.allowModelFallback) {
        continue;
      }
      break;
    }
  }

  if (lastClassified?.status === 429 || lastClassified?.isQuotaExhausted) {
    groundingCooldownUntil = Date.now() + GROUNDING_QUOTA_COOLDOWN_MS;
  }

  return {
    brief: '',
    sources: [],
    trendNotice:
      lastClassified?.status === 429
        ? 'Live trend search skipped to preserve API quota; plan generated directly from niche strategy.'
        : 'Trend research unavailable right now',
  };
}

interface DaySlotSpec {
  dayNumber: number;
  dayLabel: string;
  assignedFormat: ReelFormat;
  angleFocus: string;
}

function buildDaySlots(postsPerWeek: number, faceOnCamera: FaceOnCamera): DaySlotSpec[] {
  const weekdayMap: Record<number, string[]> = {
    3: ['Monday — Post 1', 'Wednesday — Post 2', 'Friday — Post 3'],
    4: ['Monday — Post 1', 'Wednesday — Post 2', 'Friday — Post 3', 'Sunday — Post 4'],
    5: [
      'Monday — Post 1',
      'Tuesday — Post 2',
      'Thursday — Post 3',
      'Friday — Post 4',
      'Sunday — Post 5',
    ],
    6: [
      'Monday — Post 1',
      'Tuesday — Post 2',
      'Wednesday — Post 3',
      'Friday — Post 4',
      'Saturday — Post 5',
      'Sunday — Post 6',
    ],
    7: [
      'Monday — Post 1',
      'Tuesday — Post 2',
      'Wednesday — Post 3',
      'Thursday — Post 4',
      'Friday — Post 5',
      'Saturday — Post 6',
      'Sunday — Post 7',
    ],
  };

  const formatPool = faceOnCamera === 'no' ? FACELESS_FORMATS : ALLOWED_FORMATS;
  const angleLanes = [
    'Actionable quick-win tutorial or step-by-step fix',
    'Common beginner myth or mistake to bust',
    'Relatable real-life story or mindset shift',
    'Punchy 3-point checklist or save-worthy list',
    'Behind-the-scenes / realistic daily routine',
    'Specific audience question or side-by-side comparison',
    'Weekend challenge, recap, or realistic habit breakdown',
  ];

  const labels = weekdayMap[postsPerWeek] || weekdayMap[5];
  return labels.map((dayLabel, idx) => ({
    dayNumber: idx + 1,
    dayLabel,
    assignedFormat: formatPool[idx % formatPool.length],
    angleFocus: angleLanes[idx % angleLanes.length],
  }));
}

function buildCompactDataContext(
  confirmedInsights?: InstagramInsightsData,
  insightsSummary?: InsightsSummary,
  previousResults: PreviousResultItem[] = []
): string {
  const lines: string[] = [];

  if (insightsSummary?.hasData) {
    lines.push(
      `INSIGHTS SUMMARY (${insightsSummary.totalPostsAnalyzed} posts): ${insightsSummary.summary}`
    );
    if (insightsSummary.bestFormatsAndTopics) {
      lines.push(`- Best: ${insightsSummary.bestFormatsAndTopics}`);
    }
    if (insightsSummary.weakestFormatsAndTopics) {
      lines.push(`- Weakest: ${insightsSummary.weakestFormatsAndTopics}`);
    }
    if (insightsSummary.strongestHookStyles) {
      lines.push(`- Strong hooks: ${insightsSummary.strongestHookStyles}`);
    }
    if (insightsSummary.bestPostingTimes) {
      lines.push(`- Active times: ${insightsSummary.bestPostingTimes}`);
    }
    if (insightsSummary.audienceWantsMoreOf) {
      lines.push(`- Audience wants: ${insightsSummary.audienceWantsMoreOf}`);
    }
  } else if (confirmedInsights && confirmedInsights.reels.length > 0) {
    lines.push(
      `CONFIRMED INSTAGRAM STATS (Followers: ${confirmedInsights.followerCount}, Active: ${confirmedInsights.activeTimes}):`
    );
    confirmedInsights.reels.slice(0, 6).forEach((r, i) => {
      lines.push(
        `${i + 1}. "${r.topicOrSnippet}" (${r.format}) -> Views: ${r.views}, Saves: ${r.saves}, Shares: ${r.shares}`
      );
    });
  }

  if (previousResults.length > 0) {
    lines.push('LOGGED RESULTS LOOP:');
    previousResults.slice(0, 5).forEach((r, idx) => {
      lines.push(
        `${idx + 1}. [${r.format}] "${r.theme}" -> Views: ${r.views}, Saves: ${r.saves}, Shares: ${r.shares}`
      );
    });
  }

  return lines.join('\n');
}

function chunkDaySlots(slots: DaySlotSpec[]): DaySlotSpec[][] {
  if (slots.length <= 3) return [slots];
  if (slots.length === 4) return [slots.slice(0, 2), slots.slice(2, 4)];
  if (slots.length === 7) return [slots.slice(0, 3), slots.slice(3, 5), slots.slice(5, 7)];
  const chunks: DaySlotSpec[][] = [];
  for (let i = 0; i < slots.length; i += 3) {
    chunks.push(slots.slice(i, i + 3));
  }
  return chunks;
}

function buildBatchDaysPrompt(
  input: PlanInput,
  batchSlots: DaySlotSpec[],
  trendBrief: string,
  voiceProfile?: CreatorVoiceProfile,
  dataContext = '',
  includeWeeklySummary = false,
  previousResults: PreviousResultItem[] = [],
  alreadyCoveredDays: ReelDayPlan[] = []
): string {
  const voiceLine = voiceProfile
    ? `VOICE: tone="${voiceProfile.tone}"; pacing="${voiceProfile.sentenceLength}"; slang="${voiceProfile.slangAndPhrases}"; hooks="${voiceProfile.favoriteHookStyles}"; bestTopics="${voiceProfile.topPerformingTopics}".`
    : '';

  const hasData = Boolean(dataContext.trim());
  const slotLines = batchSlots
    .map(
      (s) =>
        `- dayNumber=${s.dayNumber}, dayLabel="${s.dayLabel}", assignedFormat="${s.assignedFormat}", angleFocus="${s.angleFocus}"`
    )
    .join('\n');

  const avoidLines =
    alreadyCoveredDays.length > 0
      ? `\nDO NOT REPEAT ANY OF THESE EARLIER DAYS (keep every topic, hook, and angle completely distinct):\n${alreadyCoveredDays
          .map((d) => `- Day ${d.dayNumber} (${d.format}): ${d.theme} — ${d.idea}`)
          .join('\n')}`
      : '';

  const summaryBlock = includeWeeklySummary
    ? `\nALSO INCLUDE IN JSON ROOT:
- "planSummary": concise 2-sentence Instagram Reels weekly strategy summary for niche="${input.niche}", audience="${input.targetAudience}", goal="${GOAL_LABELS[input.goal]}".
- "lastWeekSummary": ${
        previousResults.length > 0
          ? `1–2 sentences summarizing ONLY these logged results:\n${previousResults
              .slice(0, 5)
              .map((r) => `- ${r.theme} (${r.format}): ${r.views} views, ${r.saves} saves, ${r.shares} shares`)
              .join('\n')}`
          : '"" (empty string)'
      }`
    : '';

  return `Create ${batchSlots.length} distinct, ready-to-shoot Instagram Reel plans in JSON ("days" array with exact dayNumber & dayLabel):
${slotLines}

NICHE: ${input.niche} | AUDIENCE: ${input.targetAudience} | GOAL: ${GOAL_LABELS[input.goal]} | TONE: ${TONE_LABELS[input.tone]}
${getLanguageGuidelines(input.language, input.regionalNote)}
${getCameraAndGearRules(input.faceOnCamera, input.gear)}
${voiceLine}
${dataContext ? `\nCREATOR DATA:\n${dataContext}` : ''}
${trendBrief ? `\nTRENDS:\n${trendBrief.slice(0, 600)}` : ''}${avoidLines}${summaryBlock}

Rules for EVERY day in "days":
- Make each day's topic, hook, and angle 100% distinct from the other days.
- "estimatedDuration": 20–40s (for example "28–35s").
- "hook" + 3 "alternativeHooks": exact spoken/shown line for 0:00–0:03 in ${input.language}.
- WORD-FOR-WORD SPOKEN SCRIPT (NEVER write a summary or outline — write the exact sentences the creator speaks out loud, ~80–130 spoken words total for a 20–40 second Reel, strictly matching ${input.language} and the Creator Voice Profile).
- "scriptSections": provide ALL 4 timestamped sections in exact order:
  1. { timestamp: "0:00–0:03", label: "Hook", spoken: exact opening line, onScreenText: punchy screen text, camera: exact visual matching ${input.faceOnCamera} & ${input.gear} }
  2. { timestamp: "0:03–0:10", label: "Setup", spoken: exact setup lines framing the problem/context, onScreenText: ..., camera: ... }
  3. { timestamp: "0:10–0:32", label: "Main content", spoken: exact step-by-step / story lines (bulk of the 80–130 spoken words), onScreenText: ..., camera: ... }
  4. { timestamp: "0:32–0:40", label: "Call to action", spoken: exact closing CTA line, onScreenText: ..., camera: ... }
- "shotList": 3–5 practical shots strictly matching gear="${input.gear}" and faceOnCamera="${input.faceOnCamera}".
- "onScreenText": 3–4 short punchy lines in ${input.language}.
- "caption": short, natural caption + CTA in ${input.language}.
- "hashtags": EXACTLY 5 relevant Instagram hashtags.
- "whyThisWorks": 1 short line in plain, simple everyday words explaining why the hook works (no jargon).
- "howToFilmIt": beginner-friendly { framing, lighting, pacing } — keep each one short, plain, and easy to follow for faceOnCamera="${input.faceOnCamera}" and gear="${input.gear}".
- "whyThisBasedOnData": ${hasData ? '1 short honest sentence tying this Reel to the creator data above' : '""'}`;
}

async function startServer() {
  const app = express();
  // Trust the first proxy hop so req.ip reflects the real client IP without trusting arbitrary X-Forwarded-For chains
  app.set('trust proxy', 1);
  app.use(
    compression({
      threshold: 1024,
      filter: (req, res) => {
        if (req.path === '/api/generate-plan') return false;
        const ct = res.getHeader('Content-Type');
        if (typeof ct === 'string' && ct.includes('text/event-stream')) return false;
        return compression.filter(req, res);
      },
    })
  );

  // Strict same-origin / APP_URL CORS guard (never wildcard * on authenticated endpoints)
  const allowedOrigins = new Set<string>([
    `http://localhost:${PORT}`,
    `http://127.0.0.1:${PORT}`,
  ]);
  if (process.env.APP_URL) {
    try {
      allowedOrigins.add(new URL(process.env.APP_URL).origin);
    } catch {
      // Ignore malformed APP_URL
    }
  }

  app.use((req: Request, res: Response, next: NextFunction) => {
    const origin = req.headers.origin;
    if (origin) {
      const forwardedHost = req.headers['x-forwarded-host'];
      const reqHost = typeof forwardedHost === 'string' ? forwardedHost.split(',')[0].trim() : req.headers.host;
      let sameHostOrigin = false;
      try {
        const parsedOrigin = new URL(origin);
        if (reqHost && parsedOrigin.host === reqHost) {
          sameHostOrigin = true;
        }
      } catch {
        sameHostOrigin = false;
      }

      if (allowedOrigins.has(origin) || sameHostOrigin) {
        res.setHeader('Access-Control-Allow-Origin', origin);
        res.setHeader('Vary', 'Origin');
        res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, PATCH, DELETE, OPTIONS');
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      } else if (req.path.startsWith('/api/')) {
        res.status(403).json({ error: 'Cross-origin request blocked.' });
        return;
      }
    }

    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  const standardJsonParser = express.json({ limit: '192kb' });
  app.use((req: Request, res: Response, next: NextFunction) => {
    if (req.path === '/api/analyze-screenshot') {
      next();
      return;
    }
    standardJsonParser(req, res, next);
  });

  app.get('/api/health', (_req: Request, res: Response) => {
    const key = process.env.GEMINI_API_KEY;
    res.json({
      ok: true,
      geminiConfigured: Boolean(key && key !== 'MY_GEMINI_API_KEY'),
      primaryModel: PRIMARY_MODEL,
      fallbackModel: FALLBACK_MODEL,
    });
  });

  // Public non-sensitive app configuration (maintenance flag, announcement banner, pricing labels)
  app.get('/api/public-config', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    res.json(getPublicAppConfig());
  });

  // Server-decided admin status check using Firebase ID token verification
  app.get('/api/auth/admin-check', async (req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    const caller = await verifyDecodedFirebaseToken(req.headers.authorization);
    res.json({ isAdmin: isVerifiedAdminCaller(caller) });
  });

  // Signed-in user's own entitlements & account summary (never reads uid/email from body/query)
  app.get('/api/user/me', requireVerifiedUser, (req: AuthenticatedRequest, res: Response) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    const user = req.verifiedUser!;
    touchUserRecord(user.uid, user.email, user.name);
    res.json({ entitlements: computeUserEntitlements(user.uid) });
  });

  // Server-only promo code redemption (rate limited, generic error on any invalid code)
  app.post(
    '/api/redeem-code',
    requireVerifiedUser,
    enforceOperationalAccess,
    (req: AuthenticatedRequest, res: Response) => {
      const caller = req.verifiedUser!;
      const uidRate = checkRateLimit(`redeem:uid:${caller.uid}`, 5, 15 * 60 * 1000);
      const ipRate = checkRateLimit(`redeem:ip:${getClientIp(req)}`, 10, 15 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many code attempts. Please wait ${wait}s and try again.`,
        });
        return;
      }

      const rawCode = sanitizeText(asRecord(req.body).code, 40);
      const result = redeemPromoCodeForUser(caller.uid, caller.email, caller.name, rawCode);
      if (!result.ok) {
        res.status(400).json({ error: result.error });
        return;
      }
      res.json({ entitlements: result.entitlements, message: result.message });
    }
  );

  // User feedback submission
  app.post(
    '/api/feedback',
    requireVerifiedUser,
    enforceOperationalAccess,
    (req: AuthenticatedRequest, res: Response) => {
      const caller = req.verifiedUser!;
      const rate = checkRateLimit(`fb:uid:${caller.uid}`, 5, 10 * 60 * 1000);
      if (!rate.allowed) {
        res.status(429).json({
          error: `Too many feedback submissions. Please wait ${rate.retryAfterSec}s.`,
        });
        return;
      }

      const body = asRecord(req.body);
      const category = sanitizeText(body.category, 60) || 'General';
      const message = sanitizeText(body.message, 800);
      if (message.length < 5) {
        res.status(400).json({ error: 'Please write at least 5 characters of feedback.' });
        return;
      }

      const entry = addUserFeedback(caller.uid, caller.email, caller.name, category, message);
      res.json({ ok: true, id: entry.id });
    }
  );

  // ============================================================================
  // OWNER-ONLY /api/admin/* ROUTES (Protected by ONE shared requireAdmin middleware)
  // ============================================================================
  app.use('/api/admin', (_req: Request, res: Response, next: NextFunction) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    next();
  }, requireAdmin);

  app.get('/api/admin/overview', (_req: Request, res: Response) => {
    res.json(buildOverviewData());
  });

  app.get('/api/admin/users', (req: Request, res: Response) => {
    const q = sanitizeText(req.query?.q, 100);
    res.json({ users: searchUsers(q) });
  });

  app.post('/api/admin/users/:uid/action', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    const targetUid = sanitizeText(req.params.uid, 128);
    if (!targetUid || !FIELD_LIMITS.idPattern.test(targetUid)) {
      res.status(400).json({ error: 'Invalid user ID.' });
      return;
    }

    const body = asRecord(req.body);
    const action = sanitizeText(body.action, 40) as
      | 'change_plan'
      | 'give_extra_plans'
      | 'reset_free_limit'
      | 'block'
      | 'unblock';
    const validActions = new Set([
      'change_plan',
      'give_extra_plans',
      'reset_free_limit',
      'block',
      'unblock',
    ]);
    if (!validActions.has(action)) {
      res.status(400).json({ error: 'Invalid admin user action.' });
      return;
    }

    const planType = sanitizeText(body.planType, 20) as PlanTier;
    const extraPlans = Number(body.extraPlans || 1);
    const expiryDays = Number(body.expiryDays || 30);

    const updated = applyAdminUserAction(targetUid, action, {
      planType,
      extraPlans,
      expiryDays,
    });
    if (!updated) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }

    appendAuditLog(admin.uid, admin.email, `user.${action}`, targetUid, updated.details);
    res.json({ user: updated.user });
  });

  app.get('/api/admin/users/:uid/plans', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    const targetUid = sanitizeText(req.params.uid, 128);
    if (!targetUid || !FIELD_LIMITS.idPattern.test(targetUid)) {
      res.status(400).json({ error: 'Invalid user ID.' });
      return;
    }
    const plans = getUserPlansReadOnly(targetUid);
    appendAuditLog(
      admin.uid,
      admin.email,
      'user.view_plans',
      targetUid,
      `Viewed ${plans.length} saved plan(s)`
    );
    res.json({ plans });
  });

  app.get('/api/admin/codes', (_req: Request, res: Response) => {
    res.json({ codes: listPromoCodes() });
  });

  app.post('/api/admin/codes', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    const body = asRecord(req.body);
    const count = Number(body.count ?? 1);
    if (!Number.isInteger(count) || count < 1 || count > 100) {
      res.status(400).json({ error: 'Count must be an integer between 1 and 100.' });
      return;
    }

    const type = sanitizeText(body?.type, 30) as PromoCodeType;
    if (type !== 'trial_days' && type !== 'percent_discount' && type !== 'free_upgrade') {
      res.status(400).json({ error: 'Invalid code type.' });
      return;
    }

    const value = Math.floor(Number(body?.value || 0));
    if (type === 'percent_discount' && (value < 1 || value > 100)) {
      res.status(400).json({ error: 'Discount percentage must be between 1 and 100.' });
      return;
    }
    if ((type === 'trial_days' || type === 'free_upgrade') && (value < 1 || value > 365)) {
      res.status(400).json({ error: 'Duration days must be between 1 and 365.' });
      return;
    }

    const targetPlan = sanitizeText(body?.targetPlan, 20) === 'creator' ? 'creator' : 'pro';
    const maxUses = Math.max(1, Math.min(10000, Math.floor(Number(body?.maxUses || 1))));
    const expiryDateStr = sanitizeText(body?.expiresAt, 40);
    const parsedExpiry = expiryDateStr ? Date.parse(expiryDateStr) : Date.now() + 30 * 86_400_000;
    const expiresAtMs = Number.isFinite(parsedExpiry) && parsedExpiry > Date.now()
      ? parsedExpiry
      : Date.now() + 30 * 86_400_000;
    const note = sanitizeText(body?.note, 200);

    const created = createPromoCodes({
      count,
      type,
      value,
      targetPlan,
      maxUses,
      expiresAtMs,
      note,
    });

    appendAuditLog(
      admin.uid,
      admin.email,
      'code.create',
      `${created.length} code(s)`,
      `Created ${created.length} ${type} code(s) (${targetPlan}, maxUses=${maxUses})`
    );
    res.json({ created });
  });

  app.patch('/api/admin/codes/:codeId/deactivate', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    const codeId = sanitizeText(req.params.codeId, 128);
    if (!codeId || !FIELD_LIMITS.idPattern.test(codeId)) {
      res.status(400).json({ error: 'Invalid code ID.' });
      return;
    }
    const updated = deactivatePromoCode(codeId);
    if (!updated) {
      res.status(404).json({ error: 'Promo code not found.' });
      return;
    }
    appendAuditLog(admin.uid, admin.email, 'code.deactivate', updated.code, 'Deactivated promo code');
    res.json({ code: updated });
  });

  app.get('/api/admin/settings', (_req: Request, res: Response) => {
    res.json({ settings: getAdminSettings() });
  });

  app.put('/api/admin/settings', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    const body = asRecord(req.body) as Partial<AdminSettingsData>;
    const current = getAdminSettings();
    const rawNames = asRecord(body.planNames);
    const rawPrices = asRecord(body.planPricesInr);

    const next: AdminSettingsData = {
      freePlanLimit:
        typeof body.freePlanLimit === 'number' && Number.isFinite(body.freePlanLimit)
          ? Math.max(0, Math.min(50, Math.floor(body.freePlanLimit)))
          : current.freePlanLimit,
      planNames: {
        free: sanitizeText(rawNames.free, 40) || current.planNames.free,
        creator: sanitizeText(rawNames.creator, 40) || current.planNames.creator,
        pro: sanitizeText(rawNames.pro, 40) || current.planNames.pro,
      },
      planPricesInr: {
        free: sanitizeText(rawPrices.free, 10) || current.planPricesInr.free,
        creator: sanitizeText(rawPrices.creator, 10) || current.planPricesInr.creator,
        pro: sanitizeText(rawPrices.pro, 10) || current.planPricesInr.pro,
      },
      maintenanceMode:
        typeof body.maintenanceMode === 'boolean' ? body.maintenanceMode : current.maintenanceMode,
      announcementBanner:
        typeof body.announcementBanner === 'string'
          ? sanitizeText(body.announcementBanner, 300)
          : current.announcementBanner,
    };

    const saved = updateAdminSettings(next);
    appendAuditLog(
      admin.uid,
      admin.email,
      'settings.update',
      'global',
      `freeLimit=${saved.freePlanLimit}, maintenance=${saved.maintenanceMode}`
    );
    res.json({ settings: saved });
  });

  app.get('/api/admin/feedback', (_req: Request, res: Response) => {
    res.json({ feedback: listFeedback() });
  });

  app.get('/api/admin/audit-logs', (_req: Request, res: Response) => {
    res.json({ auditLogs: listAuditLogs() });
  });

  app.get('/api/admin/export/users.csv', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    appendAuditLog(admin.uid, admin.email, 'export.users_csv', 'users', 'Exported users CSV');
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="reelplan-users.csv"');
    res.send(exportUsersCsv());
  });

  app.get('/api/admin/export/codes.csv', (req: AuthenticatedRequest, res: Response) => {
    const admin = req.verifiedUser!;
    appendAuditLog(admin.uid, admin.email, 'export.codes_csv', 'codes', 'Exported promo codes CSV');
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="reelplan-codes.csv"');
    res.send(exportCodesCsv());
  });

  // Analyze 1 uploaded Instagram Insights screenshot (PNG/JPG/WEBP, max 5MB, never stored)
  app.post(
    '/api/analyze-screenshot',
    requireVerifiedUser,
    enforceOperationalAccess,
    express.json({ limit: '8mb' }),
    async (req: AuthenticatedRequest, res: Response) => {
      const uid = req.verifiedUser?.uid;
      const uidRate = checkRateLimit(`shot:uid:${uid || 'anon'}`, 24, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`shot:ip:${getClientIp(req)}`, 36, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Upload rate limit reached. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: Upload rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

      const body = asRecord(req.body);
      const fileName = sanitizeText(body.fileName, 120) || 'screenshot';
      const declaredMime = sanitizeText(body.mimeType, 40).toLowerCase();
      const rawBase64 = typeof body.imageBase64 === 'string' ? body.imageBase64 : '';

      const allowedMimes = new Set(['image/png', 'image/jpeg', 'image/webp']);
      if (!allowedMimes.has(declaredMime)) {
        res.status(400).json({
          error: `"${fileName}" must be a PNG, JPG, or WEBP image.`,
          technicalDetails: `Rejected declaredMime="${declaredMime}" (allowed: png, jpeg, webp)`,
          fileName,
        });
        return;
      }

      const cleanBase64 = rawBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '').trim();
      if (!cleanBase64) {
        res.status(400).json({
          error: `"${fileName}" is empty. Please re-upload.`,
          technicalDetails: 'Empty base64 payload received by /api/analyze-screenshot',
          fileName,
        });
        return;
      }

      const buffer = Buffer.from(cleanBase64, 'base64');
      if (buffer.byteLength === 0 || buffer.byteLength > FIELD_LIMITS.maxScreenshotBytes) {
        res.status(400).json({
          error: `"${fileName}" exceeds the 5 MB limit or is invalid.`,
          technicalDetails: `Decoded byteLength=${buffer.byteLength} (limit=${FIELD_LIMITS.maxScreenshotBytes})`,
          fileName,
        });
        return;
      }

      const detectedMime = detectImageMagicMime(buffer);
      if (!detectedMime) {
        res.status(400).json({
          error: `"${fileName}" is not a valid PNG, JPG, or WEBP file.`,
          technicalDetails: `Magic bytes did not match PNG, JPEG, or WEBP (declaredMime="${declaredMime}", bytes=${buffer.byteLength})`,
          fileName,
        });
        return;
      }

      try {
        const t0 = Date.now();
        const ai = getGeminiClient();
        const prompt = `Read this Instagram Insights / Reels stats screenshot carefully.
Extract any clearly visible account metrics and Reels rows into JSON:
- followerCount, audienceAge, audienceLocation, activeTimes
- reels[]: topicOrSnippet, format (e.g. Talking Head, Tutorial, Reel), date, views, likes, comments, saves, shares, watchTime.
STRICT RULES:
1. If any number or field is NOT clearly readable in this image, set it to "unclear". NEVER guess, estimate, or invent numbers.
2. If the image is too blurry, blank, or clearly not an Instagram Insights / profile / Reels stats screen, set isReadableInstagramInsights=false and explain briefly in unreadableReason.`;

        const parsed = await callGeminiWithResilience<{
          isReadableInstagramInsights?: boolean;
          unreadableReason?: string;
          followerCount?: string;
          audienceAge?: string;
          audienceLocation?: string;
          activeTimes?: string;
          reels?: Array<Partial<ExtractedReelRow>>;
        }>(
          'analyze-screenshot',
          async (model, signal) => {
            const response = await ai.models.generateContent({
              model,
              contents: {
                parts: [
                  {
                    inlineData: {
                      mimeType: detectedMime,
                      data: cleanBase64,
                    },
                  },
                  { text: prompt },
                ],
              },
              config: {
                abortSignal: signal,
                systemInstruction:
                  'Extract exact visible numbers from Instagram Insights screenshots. Never invent or guess unclear figures.',
                maxOutputTokens: AUX_MAX_OUTPUT_TOKENS,
                responseMimeType: 'application/json',
                responseSchema: screenshotExtractionSchema,
                ...getModelConfigExtras(model),
              },
            });
            inspectAndLogGeminiResponse('analyze-screenshot', model, response);
            return parseJsonResponse(response.text, 'analyze-screenshot');
          },
          undefined,
          FAST_CALL_TIMEOUT_MS
        );

        if (parsed.isReadableInstagramInsights === false) {
          const reason =
            sanitizeText(parsed.unreadableReason, 220) ||
            `"${fileName}" was not readable as an Instagram Insights screenshot. Please re-upload a clearer image.`;
          res.status(422).json({
            error: reason,
            technicalDetails: `HTTP 422 Unreadable Screenshot | Model flagged isReadableInstagramInsights=false | Reason: ${reason}`,
            fileName,
          });
          return;
        }

        const reels: ExtractedReelRow[] = Array.isArray(parsed.reels)
          ? parsed.reels.slice(0, 15).map((r, idx) => ({
              id: `${Date.now()}_${idx}_${crypto.randomBytes(2).toString('hex')}`,
              topicOrSnippet: sanitizeText(r.topicOrSnippet, 180) || 'unclear',
              format: sanitizeText(r.format, 50) || 'unclear',
              date: sanitizeText(r.date, 40) || 'unclear',
              views: sanitizeText(r.views, 30) || 'unclear',
              likes: sanitizeText(r.likes, 30) || 'unclear',
              comments: sanitizeText(r.comments, 30) || 'unclear',
              saves: sanitizeText(r.saves, 30) || 'unclear',
              shares: sanitizeText(r.shares, 30) || 'unclear',
              watchTime: sanitizeText(r.watchTime, 40) || 'unclear',
              sourceFileName: fileName,
            }))
          : [];

        console.log('[Screenshot Read]', {
          fileName,
          reelsFound: reels.length,
          durationMs: Date.now() - t0,
        });

        res.json({
          fileName,
          extracted: {
            followerCount: sanitizeText(parsed.followerCount, 40) || 'unclear',
            audienceAge: sanitizeText(parsed.audienceAge, 120) || 'unclear',
            audienceLocation: sanitizeText(parsed.audienceLocation, 120) || 'unclear',
            activeTimes: sanitizeText(parsed.activeTimes, 120) || 'unclear',
            reels,
          },
        });
      } catch (err) {
        const e = err as Error & { technicalDetails?: string; httpStatus?: number };
        res.status(e.httpStatus || 500).json({
          error: e.message || `Could not read "${fileName}". Please re-upload it.`,
          technicalDetails: e.technicalDetails || String(err),
          fileName,
        });
      }
    }
  );

  // Summarize confirmed Instagram Insights + merged manual results ("What your data says") with caching
  app.post(
    '/api/insights-summary',
    requireVerifiedUser,
    enforceOperationalAccess,
    async (req: AuthenticatedRequest, res: Response) => {
      const uid = req.verifiedUser?.uid || null;
      const uidRate = checkRateLimit(`ins:uid:${uid || 'anon'}`, 20, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`ins:ip:${getClientIp(req)}`, 30, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many requests. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: App rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

    const body = asRecord(req.body);
    const confirmedInsights = sanitizeInsightsData(body.insights);
    const previousResults = sanitizePreviousResults(body.previousResults);
    const niche = sanitizeText(body.niche, FIELD_LIMITS.nicheMax) || 'Instagram Reels';

    const reelCount = confirmedInsights?.reels.length ?? 0;
    const totalPosts = reelCount + previousResults.length;

    const hasAnyOverview = Boolean(
      confirmedInsights &&
        ((confirmedInsights.followerCount && confirmedInsights.followerCount !== 'unclear') ||
          (confirmedInsights.audienceAge && confirmedInsights.audienceAge !== 'unclear') ||
          (confirmedInsights.audienceLocation && confirmedInsights.audienceLocation !== 'unclear') ||
          (confirmedInsights.activeTimes && confirmedInsights.activeTimes !== 'unclear') ||
          confirmedInsights.manualNotes)
    );

    if (totalPosts === 0 && !hasAnyOverview) {
      res.json({
        insightsSummary: {
          hasData: false,
          totalPostsAnalyzed: 0,
          fewerThanThreePosts: true,
          bestFormatsAndTopics: 'No post stats provided yet.',
          weakestFormatsAndTopics: 'No post stats provided yet.',
          strongestHookStyles: 'Not enough data yet.',
          bestPostingTimes: 'Not enough data yet.',
          audienceWantsMoreOf: 'Not enough data yet.',
          summary: 'No Instagram Insights data uploaded yet.',
        } satisfies InsightsSummary,
      });
      return;
    }

    const cacheKey = hashCacheKey({
      uid: uid || 'anon',
      niche,
      confirmedInsights,
      previousResults,
    });
    const cached = insightsCache.get(cacheKey);
    if (cached && Date.now() < cached.expiresAt) {
      res.json({ insightsSummary: cached.insightsSummary, cached: true });
      return;
    }

    try {
      const t0 = Date.now();
      const ai = getGeminiClient();
      const fewerThanThree = totalPosts < 3;

      const reelsText = (confirmedInsights?.reels || [])
        .map(
          (r, i) =>
            `${i + 1}. "${r.topicOrSnippet}" | format=${r.format} | date=${r.date} | views=${r.views} | likes=${r.likes} | comments=${r.comments} | saves=${r.saves} | shares=${r.shares} | watchTime=${r.watchTime}`
        )
        .join('\n');

      const manualText = previousResults
        .map(
          (r, i) =>
            `${i + 1}. [${r.format}] "${r.theme}" (${r.idea}) | views=${r.views} | saves=${r.saves} | shares=${r.shares}`
        )
        .join('\n');

      const prompt = `Summarize this creator's confirmed Instagram data honestly for niche "${niche}".
ACCOUNT OVERVIEW:
- Followers: ${confirmedInsights?.followerCount || 'unclear'}
- Audience age: ${confirmedInsights?.audienceAge || 'unclear'}
- Audience location: ${confirmedInsights?.audienceLocation || 'unclear'}
- Active times: ${confirmedInsights?.activeTimes || 'unclear'}
${confirmedInsights?.manualNotes ? `- Creator notes: ${confirmedInsights.manualNotes}` : ''}

SCREENSHOT / INSIGHTS POSTS (${reelCount}):
${reelsText || 'None'}

LOGGED RESULTS LOOP POSTS (${previousResults.length}):
${manualText || 'None'}

RULES:
1. Say ONLY what the numbers actually support. Never invent missing stats or claim to know the Instagram algorithm or promise reach/followers.
2. Total posts = ${totalPosts}. ${
        fewerThanThree
          ? 'Since there are FEWER THAN 3 POSTS, explicitly state in "summary" that there is too little data to draw strong patterns yet, while mentioning what the visible numbers show.'
          : 'Identify best and weakest formats/topics, hook patterns implied by top posts, best posting times (or "unclear" if not shown), and what the audience engages with most.'
      }
3. Keep each field concise (1-2 sentences).`;

      const parsed = await callGeminiWithResilience<Partial<InsightsSummary>>(
        'insights-summary',
        async (model, signal) => {
          const response = await ai.models.generateContent({
            model,
            contents: prompt,
            config: {
              abortSignal: signal,
              systemInstruction:
                'Summarize real creator Instagram numbers concisely and honestly. Never invent numbers or promise algorithm outcomes.',
              maxOutputTokens: AUX_MAX_OUTPUT_TOKENS,
              responseMimeType: 'application/json',
              responseSchema: insightsSummarySchema,
              ...getModelConfigExtras(model),
            },
          });
          inspectAndLogGeminiResponse('insights-summary', model, response);
          return parseJsonResponse<Partial<InsightsSummary>>(response.text, 'insights-summary');
        },
        undefined,
        FAST_CALL_TIMEOUT_MS
      );
      const insightsSummary: InsightsSummary = {
        hasData: true,
        totalPostsAnalyzed: totalPosts,
        fewerThanThreePosts: fewerThanThree,
        bestFormatsAndTopics:
          sanitizeText(parsed.bestFormatsAndTopics, FIELD_LIMITS.insightsFieldMax) ||
          'Not enough clear format data yet.',
        weakestFormatsAndTopics:
          sanitizeText(parsed.weakestFormatsAndTopics, FIELD_LIMITS.insightsFieldMax) ||
          'Not enough clear comparison data yet.',
        strongestHookStyles:
          sanitizeText(parsed.strongestHookStyles, FIELD_LIMITS.insightsFieldMax) ||
          'Not clearly shown in these stats.',
        bestPostingTimes:
          sanitizeText(parsed.bestPostingTimes, FIELD_LIMITS.insightsFieldMax) ||
          confirmedInsights?.activeTimes ||
          'unclear',
        audienceWantsMoreOf:
          sanitizeText(parsed.audienceWantsMoreOf, FIELD_LIMITS.insightsFieldMax) ||
          'More posts like your highest-saved Reels.',
        summary:
          sanitizeText(parsed.summary, FIELD_LIMITS.insightsFieldMax) ||
          (fewerThanThree
            ? `Only ${totalPosts} post(s) provided — too little data for strong conclusions yet.`
            : 'Summary built from your confirmed Instagram numbers.'),
      };

      insightsCache.set(cacheKey, {
        insightsSummary,
        expiresAt: Date.now() + 30 * 60 * 1000,
      });
      if (insightsCache.size > 500) {
        const firstKey = insightsCache.keys().next().value;
        if (firstKey) insightsCache.delete(firstKey);
      }

      console.log('[Insights Summary]', { totalPosts, durationMs: Date.now() - t0 });
      res.json({ insightsSummary });
    } catch (err) {
      const e = err as Error & { technicalDetails?: string; httpStatus?: number };
      res.status(e.httpStatus || 500).json({
        error: e.message || 'Could not summarize your Instagram insights right now.',
        technicalDetails: e.technicalDetails || String(err),
      });
    }
  });

  // Step 1: Analyze past posts (+ optional insights) into an editable Creator Voice Profile (cached!)
  app.post(
    '/api/analyze-voice',
    requireVerifiedUser,
    enforceOperationalAccess,
    async (req: AuthenticatedRequest, res: Response) => {
      const uid = req.verifiedUser?.uid || null;
      const uidRate = checkRateLimit(`voice:uid:${uid || 'anon'}`, 15, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`voice:ip:${getClientIp(req)}`, 25, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many requests. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: App rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

    const body = asRecord(req.body);
    const validation = validatePlanInput(body.input ?? body);
    if (!validation.ok) {
      res.status(400).json({ error: validation.error });
      return;
    }
    const input = validation.input;
    const insightsSummary = sanitizeInsightsSummaryInput(body.insightsSummary);

    if (!input.pastPosts && !insightsSummary?.hasData) {
      const fallbackProfile: CreatorVoiceProfile = {
        hasPastPosts: false,
        tone: `${TONE_LABELS[input.tone]}, conversational and direct`,
        sentenceLength: 'Short, punchy 5–10 word lines built for Reels pacing',
        slangAndPhrases:
          input.language === 'Hinglish'
            ? `Natural casual Indian creator Hinglish${input.regionalNote ? ` (${input.regionalNote})` : ''}`
            : input.language === 'Hindi'
              ? `Everyday spoken Hindi${input.regionalNote ? ` (${input.regionalNote})` : ''}`
              : `Clear conversational English${input.regionalNote ? ` (${input.regionalNote})` : ''}`,
        favoriteHookStyles: 'Curiosity gap, common mistake call-outs, and quick list openings',
        topPerformingTopics: `Core ${input.niche} questions for ${input.targetAudience}`,
        summary: `No past posts provided — using your ${TONE_LABELS[input.tone]} tone and ${input.language} language settings.`,
      };
      res.json({ voiceProfile: fallbackProfile });
      return;
    }

    const cacheKey = hashCacheKey({
      uid: uid || 'anon',
      niche: input.niche,
      language: input.language,
      regionalNote: input.regionalNote,
      tone: input.tone,
      pastPosts: input.pastPosts,
      bestPostsNote: input.bestPostsNote,
      insightsSummary: insightsSummary || null,
    });
    const cached = voiceCache.get(cacheKey);
    if (cached && Date.now() < cached.expiresAt) {
      res.json({ voiceProfile: cached.voiceProfile, cached: true });
      return;
    }

    try {
      const t0 = Date.now();
      const ai = getGeminiClient();
      const prompt = `Analyze this Instagram Reels creator in "${input.niche}" (${input.language}${
        input.regionalNote ? `, ${input.regionalNote}` : ''
      }, tone: ${TONE_LABELS[input.tone]}).

${input.pastPosts ? `PAST POSTS:\n${input.pastPosts}` : 'No past captions pasted.'}
${input.bestPostsNote ? `\nCREATOR NOTE ON WHAT DID BEST:\n${input.bestPostsNote}` : ''}
${
  insightsSummary?.hasData
    ? `\nCONFIRMED INSTAGRAM INSIGHTS:\n- Best formats/topics: ${insightsSummary.bestFormatsAndTopics}\n- Strongest hooks: ${insightsSummary.strongestHookStyles}\n- Audience wants more of: ${insightsSummary.audienceWantsMoreOf}`
    : ''
}

Extract a concise Creator Voice Profile capturing tone, sentence length, slang/phrases, favorite hook styles, and top-performing topics.`;

      const parsed = await callGeminiWithResilience<Partial<CreatorVoiceProfile>>(
        'analyze-voice',
        async (model, signal) => {
          const response = await ai.models.generateContent({
            model,
            contents: prompt,
            config: {
              abortSignal: signal,
              systemInstruction:
                'Analyze an Instagram Reels creator voice concisely from their past posts and Insights. Do not invent facts.',
              maxOutputTokens: AUX_MAX_OUTPUT_TOKENS,
              responseMimeType: 'application/json',
              responseSchema: voiceProfileSchema,
              ...getModelConfigExtras(model),
            },
          });
          inspectAndLogGeminiResponse('analyze-voice', model, response);
          return parseJsonResponse<Partial<CreatorVoiceProfile>>(response.text, 'analyze-voice');
        },
        undefined,
        FAST_CALL_TIMEOUT_MS
      );
      const voiceProfile: CreatorVoiceProfile = {
        hasPastPosts: Boolean(input.pastPosts),
        tone: sanitizeText(parsed.tone, FIELD_LIMITS.voiceFieldMax) || TONE_LABELS[input.tone],
        sentenceLength:
          sanitizeText(parsed.sentenceLength, FIELD_LIMITS.voiceFieldMax) || 'Short punchy lines',
        slangAndPhrases:
          sanitizeText(parsed.slangAndPhrases, FIELD_LIMITS.voiceFieldMax) || 'Natural everyday phrasing',
        favoriteHookStyles:
          sanitizeText(parsed.favoriteHookStyles, FIELD_LIMITS.voiceFieldMax) || 'Direct call-outs',
        topPerformingTopics:
          sanitizeText(parsed.topPerformingTopics, FIELD_LIMITS.voiceFieldMax) || input.niche,
        summary:
          sanitizeText(parsed.summary, FIELD_LIMITS.voiceFieldMax) ||
          'Voice profile extracted from your creator inputs.',
      };

      voiceCache.set(cacheKey, {
        voiceProfile,
        expiresAt: Date.now() + 30 * 60 * 1000,
      });
      if (voiceCache.size > 500) {
        const firstKey = voiceCache.keys().next().value;
        if (firstKey) voiceCache.delete(firstKey);
      }

      console.log('[Voice Profile]', { durationMs: Date.now() - t0 });
      res.json({ voiceProfile });
    } catch (err) {
      const e = err as Error & { technicalDetails?: string; httpStatus?: number };
      res.status(e.httpStatus || 500).json({
        error: e.message || 'Could not analyze your voice right now. Please try again.',
        technicalDetails: e.technicalDetails || String(err),
      });
    }
  });

  // Step 2: Sequential <=3-day batch generation with SSE streaming & higher output tokens
  app.post(
    '/api/generate-plan',
    requireVerifiedUser,
    enforceOperationalAccess,
    async (req: AuthenticatedRequest, res: Response) => {
      const planStartMs = Date.now();
      const uid = req.verifiedUser!.uid;
      if (!isVerifiedAdminCaller(req.verifiedUser || null)) {
        const quota = canUserGeneratePlan(uid);
        if (!quota.allowed) {
          res.status(403).json({ error: quota.reason || 'Plan limit reached.' });
          return;
        }
      }
      const uidRate = checkRateLimit(`gen:uid:${uid}`, 8, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`gen:ip:${getClientIp(req)}`, 14, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many plan requests. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: App rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

      const body = asRecord(req.body);
      const validation = validatePlanInput(body.input ?? body);
      if (!validation.ok) {
        res.status(400).json({ error: validation.error });
        return;
      }
      const input = validation.input;
      const voiceProfile = sanitizeVoiceProfile(body.voiceProfile);
      const previousResults = sanitizePreviousResults(body.previousResults);
      const confirmedInsights = sanitizeInsightsData(body.confirmedInsights);
      const insightsSummary = sanitizeInsightsSummaryInput(body.insightsSummary);
      const skipGrounding = Boolean(body.skipGrounding);

      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.flushHeaders?.();

      let clientDisconnected = false;
      res.on('close', () => {
        if (!res.writableEnded) {
          clientDisconnected = true;
        }
      });

      const sendEvent = (payload: Record<string, unknown>) => {
        if (!res.writableEnded && !clientDisconnected) {
          res.write(`data: ${JSON.stringify(payload)}\n\n`);
        }
      };

      try {
        const ai = getGeminiClient();
        const slots = buildDaySlots(input.postsPerWeek, input.faceOnCamera);
        const batches = chunkDaySlots(slots);
        const dataContext = buildCompactDataContext(
          confirmedInsights,
          insightsSummary,
          previousResults
        );

        sendEvent({
          type: 'progress',
          step: 'research',
          message: skipGrounding
            ? `Building your ${input.postsPerWeek}-day Reels plan...`
            : `Checking niche trends & preparing Days 1–${batches[0].length}...`,
          completedCount: 0,
          totalDays: input.postsPerWeek,
        });

        // 1. Optional lightweight trend lookup FIRST (single attempt, never bursts or retries on 429)
        const trendStartMs = Date.now();
        const trendResult = await researchNicheTrendsGraceful(ai, input, skipGrounding);
        const trendResearchMs = Date.now() - trendStartMs;

        // 2. Generate in batches of <= 3 days sequentially (so scripts stay full-length & never time out)
        const daysStartMs = Date.now();
        const generatedDays: ReelDayPlan[] = [];
        let completedCount = 0;
        let parsedPlanSummary = '';
        let parsedLastWeekSummary = '';

        for (let bIdx = 0; bIdx < batches.length; bIdx++) {
          if (clientDisconnected || res.writableEnded) {
            return;
          }
          const batchSlots = batches[bIdx];
          const firstDay = batchSlots[0].dayNumber;
          const lastDay = batchSlots[batchSlots.length - 1].dayNumber;
          const rangeLabel = firstDay === lastDay ? `Day ${firstDay}` : `Days ${firstDay}–${lastDay}`;
          const isFirstBatch = bIdx === 0;

          sendEvent({
            type: 'progress',
            step: 'writing',
            message: `Writing ${rangeLabel} of ${input.postsPerWeek} (${completedCount} ready)...`,
            completedCount,
            totalDays: input.postsPerWeek,
          });

          const batchPrompt = buildBatchDaysPrompt(
            input,
            batchSlots,
            trendResult.brief,
            voiceProfile,
            dataContext,
            isFirstBatch,
            previousResults,
            generatedDays
          );

          const batchResult = await callGeminiWithResilience<{
            planSummary: string;
            lastWeekSummary: string;
            days: ReelDayPlan[];
          }>(
            `generate-plan-batch-${bIdx + 1}`,
            async (model, signal) => {
              const resp = await ai.models.generateContent({
                model,
                contents: batchPrompt,
                config: {
                  abortSignal: signal,
                  systemInstruction: SYSTEM_RULES,
                  maxOutputTokens: BATCH_MAX_OUTPUT_TOKENS,
                  responseMimeType: 'application/json',
                  responseSchema: isFirstBatch ? batchPlanWithSummarySchema : batchDaysOnlySchema,
                  ...getModelConfigExtras(model),
                },
              });
              inspectAndLogGeminiResponse(`generate-plan-batch-${bIdx + 1}`, model, resp);
              const parsed = parseJsonResponse<{
                planSummary?: string;
                lastWeekSummary?: string;
                days?: Array<Partial<ReelDayPlan>>;
              }>(resp.text, `generate-plan-batch-${bIdx + 1}`);

              const rawBatchDays = Array.isArray(parsed.days) ? parsed.days : [];
              if (rawBatchDays.length < batchSlots.length) {
                throw new Error(
                  `TRUNCATED_OUTPUT: Received ${rawBatchDays.length} of ${batchSlots.length} expected days in ${rangeLabel}.`
                );
              }

              const normalizedBatchDays: ReelDayPlan[] = batchSlots.map((slot, idx) => {
                const matched =
                  rawBatchDays.find((d) => Number(d.dayNumber) === slot.dayNumber) ||
                  rawBatchDays[idx];
                if (!matched) {
                  throw new Error(`TRUNCATED_OUTPUT: Missing Day ${slot.dayNumber} in ${rangeLabel}.`);
                }
                return normalizeDay(
                  { ...matched, dayNumber: slot.dayNumber, dayLabel: slot.dayLabel },
                  slot.dayNumber,
                  input.faceOnCamera,
                  slot.dayLabel,
                  true
                );
              });

              return {
                planSummary: parsed.planSummary || '',
                lastWeekSummary: parsed.lastWeekSummary || '',
                days: normalizedBatchDays,
              };
            },
            (retryMsg) => {
              sendEvent({
                type: 'progress',
                step: 'writing',
                message: `${rangeLabel}: ${retryMsg}`,
                completedCount,
                totalDays: input.postsPerWeek,
              });
            }
          );

          if (isFirstBatch) {
            parsedPlanSummary = batchResult.planSummary;
            parsedLastWeekSummary = batchResult.lastWeekSummary;
          }

          const normalizedBatchDays = batchResult.days;

          for (const day of normalizedBatchDays) {
            completedCount += 1;
            sendEvent({
              type: 'day',
              day,
              completedCount,
              totalDays: input.postsPerWeek,
            });
          }

          generatedDays.push(...normalizedBatchDays);
        }

        const daysGenerationMs = Date.now() - daysStartMs;
        const summaryMs = 0;

        const sortedDays = [...generatedDays].sort((a, b) => a.dayNumber - b.dayNumber);
        const planSummary = sanitizeText(
          parsedPlanSummary ||
            `Plans built around formats that are working in ${input.niche}, tailored for ${input.targetAudience}.`,
          FIELD_LIMITS.planSummaryMax
        );
        const lastWeekSummary =
          previousResults.length > 0
            ? sanitizeText(parsedLastWeekSummary, FIELD_LIMITS.lastWeekSummaryMax)
            : '';

        const totalMs = Date.now() - planStartMs;
        const timings: PlanTimings = {
          trendResearchMs,
          summaryMs,
          daysGenerationMs,
          totalMs,
        };
        console.log('[Plan Timing]', {
          postsPerWeek: input.postsPerWeek,
          batches: batches.length,
          ...timings,
        });

        const planId = `plan_${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
        const combinedPastNote = [input.pastPosts, input.bestPostsNote]
          .filter(Boolean)
          .join('\n\nBest performing note:\n')
          .slice(0, FIELD_LIMITS.pastPostsCombinedMax);
        const nowMs = Date.now();

        recordPlanGenerated(uid, {
          id: planId,
          ownerId: uid,
          niche: input.niche,
          targetAudience: input.targetAudience,
          goal: input.goal,
          language: input.language,
          postsPerWeek: input.postsPerWeek,
          planSummary,
          daysCount: sortedDays.length,
          createdAtMs: nowMs,
        });

        sendEvent({
          type: 'complete',
          timings,
          plan: {
            id: planId,
            ownerId: uid,
            niche: input.niche,
            targetAudience: input.targetAudience,
            goal: input.goal,
            language: input.language,
            regionalNote: input.regionalNote || undefined,
            tone: input.tone,
            postsPerWeek: input.postsPerWeek,
            faceOnCamera: input.faceOnCamera,
            gear: input.gear,
            pastPostsNote: combinedPastNote || undefined,
            voiceProfile: voiceProfile || undefined,
            insightsSummary: insightsSummary?.hasData ? insightsSummary : undefined,
            lastWeekSummary: lastWeekSummary || undefined,
            trendNotice: trendResult.trendNotice || undefined,
            planSummary,
            days: sortedDays,
            trends: trendResult.sources,
            generationTimeMs: totalMs,
            createdAtMs: nowMs,
            updatedAtMs: nowMs,
          },
        });
        if (!res.writableEnded) {
          res.end();
        }
      } catch (err) {
        const e = err as Error & { technicalDetails?: string };
        console.error('[Plan Generation Failed]', {
          message: e.message,
          technicalDetails: e.technicalDetails,
          elapsedMs: Date.now() - planStartMs,
        });
        sendEvent({
          type: 'error',
          message: e.message || 'Could not generate your Reels plan right now. Please try again.',
          technicalDetails: e.technicalDetails || String(err),
        });
        if (!res.writableEnded) {
          res.end();
        }
      }
    }
  );

  // Step 3: Regenerate a single day with optional custom instructions
  app.post(
    '/api/regenerate-day',
    requireVerifiedUser,
    enforceOperationalAccess,
    async (req: AuthenticatedRequest, res: Response) => {
      const uid = req.verifiedUser!.uid;
      const uidRate = checkRateLimit(`regen:uid:${uid}`, 20, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`regen:ip:${getClientIp(req)}`, 30, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many regeneration requests. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: App rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

      const body = asRecord(req.body);
      const validation = validatePlanInput(body.input);
      if (!validation.ok) {
        res.status(400).json({ error: validation.error });
        return;
      }
      const input = validation.input;

      const dayNumber = Number(body?.dayNumber);
      if (!Number.isInteger(dayNumber) || dayNumber < 1 || dayNumber > 7) {
        res.status(400).json({ error: 'Invalid dayNumber.' });
        return;
      }

      const dayLabel = sanitizeText(body?.dayLabel, 60) || `Day ${dayNumber}`;
      const currentIdea = sanitizeText(body?.currentIdea, 300);
      const customInstruction = sanitizeText(
        body?.customInstruction,
        FIELD_LIMITS.customInstructionMax
      );
      const voiceProfile = sanitizeVoiceProfile(body?.voiceProfile);
      const insightsSummary = sanitizeInsightsSummaryInput(body?.insightsSummary);
      const otherDays = Array.isArray(body?.otherDaySummaries)
        ? body.otherDaySummaries
            .slice(0, 7)
            .map((s) => sanitizeText(s, 200))
            .filter(Boolean)
        : [];

      try {
        const ai = getGeminiClient();
        const prompt = `Regenerate 1 fresh Instagram Reel for ${dayLabel} (dayNumber=${dayNumber}).
NICHE: ${input.niche} | AUDIENCE: ${input.targetAudience} | GOAL: ${GOAL_LABELS[input.goal]} | TONE: ${TONE_LABELS[input.tone]}
${getLanguageGuidelines(input.language, input.regionalNote)}
${getCameraAndGearRules(input.faceOnCamera, input.gear)}
${
  voiceProfile
    ? `VOICE: tone="${voiceProfile.tone}"; pacing="${voiceProfile.sentenceLength}"; slang="${voiceProfile.slangAndPhrases}"; hooks="${voiceProfile.favoriteHookStyles}".`
    : ''
}
${
  insightsSummary?.hasData
    ? `INSIGHTS DATA: ${insightsSummary.summary} (Best: ${insightsSummary.bestFormatsAndTopics})`
    : ''
}
${customInstruction ? `CREATOR INSTRUCTION (PRIORITY): "${customInstruction}"` : ''}
DO NOT REPEAT: ${currentIdea || 'None'}
OTHER DAYS: ${otherDays.length > 0 ? otherDays.join(' | ') : 'None'}

REQUIRED OUTPUT DETAILS:
- Full word-for-word spoken script (~80–130 spoken words, 20–40s Reel) in ${input.language}.
- "scriptSections": ALL 4 sections (Hook 0:00–0:03, Setup, Main content, Call to action) — each with exact spoken line, onScreenText, and camera view.
- Short caption + EXACTLY 5 hashtags.
- "whyThisWorks" (1 short plain-English line, no jargon).
- "howToFilmIt" ({ framing, lighting, pacing } simple beginner tips matching gear="${input.gear}" and faceOnCamera="${input.faceOnCamera}").
Return JSON with dayNumber=${dayNumber}, dayLabel="${dayLabel}", realistic timeToMake, and whyThisBasedOnData${insightsSummary?.hasData ? '' : '=""'}.`;

        const day = await callGeminiWithResilience<ReelDayPlan>(
          'regenerate-day',
          async (model, signal) => {
            const response = await ai.models.generateContent({
              model,
              contents: prompt,
              config: {
                abortSignal: signal,
                systemInstruction: SYSTEM_RULES,
                maxOutputTokens: SINGLE_DAY_MAX_OUTPUT_TOKENS,
                responseMimeType: 'application/json',
                responseSchema: dayItemSchema,
                ...getModelConfigExtras(model),
              },
            });
            inspectAndLogGeminiResponse('regenerate-day', model, response);
            const parsed = parseJsonResponse<Partial<ReelDayPlan>>(response.text, 'regenerate-day');
            return normalizeDay(
              { ...parsed, dayNumber, dayLabel },
              dayNumber,
              input.faceOnCamera,
              dayLabel,
              true
            );
          }
        );

        res.json({ day });
      } catch (err) {
        const e = err as Error & { technicalDetails?: string; httpStatus?: number };
        res.status(e.httpStatus || 500).json({
          error: e.message || 'Could not regenerate this day right now. Please try again.',
          technicalDetails: e.technicalDetails || String(err),
        });
      }
    }
  );

  // Reel Coach: Review & score a user's pasted hook or script (auth verified + uid/req.ip rate-limited)
  app.post(
    '/api/coach',
    requireVerifiedUser,
    enforceOperationalAccess,
    async (req: AuthenticatedRequest, res: Response) => {
      const uid = req.verifiedUser!.uid;
      const uidRate = checkRateLimit(`coach:uid:${uid}`, 15, 10 * 60 * 1000);
      const ipRate = checkRateLimit(`coach:ip:${getClientIp(req)}`, 25, 10 * 60 * 1000);
      if (!uidRate.allowed || !ipRate.allowed) {
        const wait = Math.max(uidRate.retryAfterSec, ipRate.retryAfterSec);
        res.status(429).json({
          error: `Too many Reel Coach requests. Please wait ${wait}s and try again.`,
          technicalDetails: `Type: App rate limit (HTTP 429) | Retry after: ${wait}s`,
        });
        return;
      }

      const body = asRecord(req.body);
      if (typeof body.scriptOrHook !== 'string') {
        res.status(400).json({ error: 'Please paste your hook or script as text.' });
        return;
      }

      const cleanedRaw = body.scriptOrHook
        .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
        .trim();

      if (cleanedRaw.length < FIELD_LIMITS.coachInputMin) {
        res.status(400).json({
          error: `Please enter at least ${FIELD_LIMITS.coachInputMin} characters so Reel Coach has enough to review.`,
        });
        return;
      }
      if (cleanedRaw.length > FIELD_LIMITS.coachInputMax) {
        res.status(400).json({
          error: `Your hook or script is too long (max ${FIELD_LIMITS.coachInputMax} characters).`,
        });
        return;
      }

      const requestedLang = VALID_LANGUAGES.has(body?.language as PlanLanguage)
        ? (body.language as PlanLanguage)
        : null;
      const contentType =
        body?.contentType === 'hook' || body?.contentType === 'script'
          ? body.contentType
          : 'auto';
      const niche = sanitizeText(body?.niche, FIELD_LIMITS.coachNicheMax);

      try {
        const ai = getGeminiClient();
        const prompt = `Review this creator's Instagram Reels ${
          contentType === 'auto' ? 'hook or script' : contentType
        } in plain, simple, direct words (no jargon).
${requestedLang ? `LANGUAGE: ${requestedLang}\n${getLanguageGuidelines(requestedLang)}` : 'LANGUAGE: Reply and rewrite in the EXACT same language/style as the creator draft (English, Devanagari Hindi, or casual Hinglish).'}
${niche ? `NICHE CONTEXT: ${niche}` : ''}

CREATOR DRAFT:
"""
${cleanedRaw}
"""

TASK:
1. "score": integer from 1 to 10 (1 = weak/confusing, 10 = crisp scroll-stopping hook and clear pacing).
2. "verdict": 1 short plain sentence explaining the score.
3. "strengths": 1 to 3 concise, specific strengths (the first item is the clearest good thing about this draft).
4. "fixes": 1 to 3 concise, specific fixes (the first item is the single highest-impact fix).
5. "rewrittenVersion": a better, ready-to-film version in the same language.`;

        const result = await callGeminiWithResilience<ReelCoachResult>(
          'reel-coach',
          async (model, signal) => {
            const response = await ai.models.generateContent({
              model,
              contents: prompt,
              config: {
                abortSignal: signal,
                systemInstruction:
                  'You are a friendly, honest Instagram Reels coach. Give plain-language feedback. Always return a real score (1 to 10), clear strength, clear fix, and ready-to-record rewrite. Never mention TikTok or YouTube Shorts.',
                maxOutputTokens: COACH_MAX_OUTPUT_TOKENS,
                responseMimeType: 'application/json',
                responseSchema: coachResultSchema,
                ...getModelConfigExtras(model),
              },
            });
            inspectAndLogGeminiResponse('reel-coach', model, response);
            const parsed = parseJsonResponse<Partial<ReelCoachResult>>(response.text, 'reel-coach');

            const rawScore = Number(parsed.score);
            if (!Number.isFinite(rawScore) || rawScore < 1 || rawScore > 10) {
              throw new Error(
                `TRUNCATED_OUTPUT: Reel Coach did not return a valid 1–10 score (received: ${String(parsed.score)}).`
              );
            }

            const strengths = Array.isArray(parsed.strengths)
              ? parsed.strengths.map((s) => sanitizeText(s, 260)).filter(Boolean).slice(0, 3)
              : [];
            if (strengths.length === 0) {
              throw new Error('TRUNCATED_OUTPUT: Reel Coach did not return what is good.');
            }

            const fixes = Array.isArray(parsed.fixes)
              ? parsed.fixes.map((s) => sanitizeText(s, 260)).filter(Boolean).slice(0, 3)
              : [];
            if (fixes.length === 0) {
              throw new Error('TRUNCATED_OUTPUT: Reel Coach did not return what to fix.');
            }

            const rewrittenVersion = sanitizeText(parsed.rewrittenVersion, 2400);
            if (!rewrittenVersion) {
              throw new Error('TRUNCATED_OUTPUT: Reel Coach did not return a rewritten version.');
            }

            return {
              score: Math.round(rawScore),
              verdict:
                sanitizeText(parsed.verdict, 240) ||
                'Here is how your reel scores and how to sharpen it.',
              strengths,
              fixes,
              rewrittenVersion,
            };
          },
          undefined,
          35_000
        );

        res.json({ result });
      } catch (err) {
        const e = err as Error & { technicalDetails?: string; httpStatus?: number };
        res.status(e.httpStatus || 500).json({
          error: e.message || 'Could not review your script right now. Please try again.',
          technicalDetails: e.technicalDetails || String(err),
        });
      }
    }
  );

  // Unknown /api paths must ALWAYS return JSON 404 (never fall through to index.html)
  app.all('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });
  app.all('/api/*', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  // Return JSON error details for malformed/oversized API payloads instead of HTML
  app.use((err: unknown, req: Request, res: Response, next: NextFunction) => {
    if (req.path !== '/api' && !req.path.startsWith('/api/')) {
      next(err);
      return;
    }
    const e = err as { status?: number; statusCode?: number; type?: string; message?: string };
    const status = e.status || e.statusCode || 500;
    res.status(status).json({
      error:
        status === 413
          ? 'Uploaded image payload is too large (max 5 MB per image).'
          : e.message || 'Invalid request payload.',
      technicalDetails: `HTTP ${status} (${e.type || 'express_error'}): ${e.message || String(err)}`,
    });
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(
      express.static(distDir, {
        setHeaders: (res, filePath) => {
          if (filePath.includes(`${path.sep}assets${path.sep}`)) {
            res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
          } else if (filePath.endsWith('.html')) {
            res.setHeader('Cache-Control', 'no-cache');
          }
        },
      })
    );
    app.get('*', (_req: Request, res: Response) => {
      res.setHeader('Cache-Control', 'no-cache');
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ReelPlan server listening on http://0.0.0.0:${PORT}`);
  });
}

void startServer();
