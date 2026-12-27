# Web Application Defense: XSS and SSRF

## Cross-Site Scripting (XSS)
Reflected and stored XSS occur when untrusted user input is rendered into HTML or JavaScript without context-aware output encoding.
Mitigation: Use framework auto-escaping, never pass untrusted input to `dangerouslySetInnerHTML` or `innerHTML`, set `HttpOnly` and `Secure` flags on session cookies, and deploy a strict Content-Security-Policy (CSP) with nonces instead of `unsafe-inline`.

## Server-Side Request Forgery (SSRF)
SSRF occurs when a server fetches a user-supplied URL without validating the destination, allowing attackers to reach internal services or cloud instance metadata endpoints such as `169.254.169.254`.
Mitigation: Parse the URL, resolve DNS, and block private/loopback/link-local IP ranges (`127.0.0.0/8`, `10.0.0.0/8`, `169.254.0.0/16`, `::1`) before connecting, disable HTTP redirects to internal IPs, and require IMDSv2 on AWS EC2 instances.
