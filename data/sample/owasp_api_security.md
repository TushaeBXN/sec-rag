# OWASP API Security Top 10 Reference

## API1: Broken Object Level Authorization (BOLA)
BOLA happens when an API endpoint takes an object identifier (such as `/api/v1/invoices/1042`) and returns or modifies the record without checking whether the authenticated user owns or has permission to access that specific object.
Mitigation: Enforce object-level ownership checks in the data access layer on every request, prefer non-sequential UUIDs as defense in depth, and write automated authorization tests for cross-tenant access.

## API2: Broken Authentication
Weak token validation, unsigned JWTs (`alg: none`), missing expiration checks, or credential stuffing on login endpoints allow attackers to impersonate users.
Mitigation: Enforce short-lived access tokens with refresh token rotation, validate `iss`, `aud`, and `exp` claims strictly, and apply rate limiting and lockout on authentication endpoints.

## API4: Unrestricted Resource Consumption
Without pagination caps, payload size limits, or token-bucket rate limiting, attackers can trigger denial of service or runaway cloud bills by requesting huge page sizes or flooding expensive endpoints.
Mitigation: Enforce strict `limit` ceilings, request body size limits, per-tenant rate limits, and execution timeouts.
