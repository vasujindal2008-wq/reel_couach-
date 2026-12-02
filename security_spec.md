# ReelPlan Firestore Security Specification

## 1. Data Invariants
1. A `UserProfile` document at `/users/{userId}` can only be read, created, or updated by the verified authenticated user whose `request.auth.uid == userId`.
2. New `UserProfile` documents MUST start on `tier == 'free'` with `plansGeneratedCount` initialized to `0` or `1`. Users cannot self-escalate `tier` to `'pro'` via client writes.
3. `plansGeneratedCount` on `/users/{userId}` can only stay equal or increment by `1` per update (never decremented to bypass the 1-free-plan limit).
4. A `ReelPlan` document at `/users/{userId}/plans/{planId}` MUST belong to an existing parent `/users/{userId}` document (`exists(...)`), and `ownerId` MUST match `userId` and `request.auth.uid`.
5. `id`, `ownerId`, and `createdAt` are immutable after creation; updates on a saved plan are strictly scoped to `days` (for single-day regeneration) and `updatedAt`.
6. Every `createdAt` and `updatedAt` timestamp MUST equal `request.time`.
7. No PII (`email`, `phone`, `address`) is stored in Firestore documents; no collection allows cross-user listing or blanket reads.

## 2. The "Dirty Dozen" Attack Payloads (All Must Return PERMISSION_DENIED)
1. **Unauthenticated read/write**: Read `/users/u1/plans/p1` with `auth == null`.
2. **Unverified email write**: Create `/users/u1` with `auth.token.email_verified == false`.
3. **Cross-user profile read**: User `u2` attempts `get` on `/users/u1`.
4. **User collection scraping**: Any user attempts `list` on `/users`.
5. **Self-upgrade privilege escalation**: User `u1` creates `/users/u1` with `tier: "pro"`.
6. **Post-creation tier escalation**: User `u1` updates `/users/u1` changing `tier` from `"free"` to `"pro"`.
7. **Quota reset bypass**: User `u1` updates `/users/u1` decrementing `plansGeneratedCount` from `1` to `0`.
8. **Shadow ghost field injection**: User `u1` creates `/users/u1` or `/users/u1/plans/p1` with an extra field `isAdmin: true`.
9. **ID poisoning / oversized path ID**: User `u1` creates `/users/u1/plans/` + 200-char string or invalid chars `bad$id`.
10. **Orphaned plan write**: User `u1` creates `/users/u1/plans/p1` when `/users/u1` does not exist.
11. **Backdated or future timestamp spoofing**: User `u1` creates `/users/u1/plans/p1` with `createdAt` != `request.time`.
12. **Immutable field / unallowed update key**: User `u1` updates `/users/u1/plans/p1` modifying `ownerId` or `niche` instead of only `days` and `updatedAt`.
