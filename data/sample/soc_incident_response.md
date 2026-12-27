# SOC Incident Response & Sentinel KQL Playbook

## Triage and Containment Workflow
When a high-severity alert fires in Microsoft Sentinel, follow four steps:
1. Validate the signal: inspect source IP, user principal, and process tree to rule out known scanners or maintenance.
2. Scope the blast radius: pivot on the compromised account, host, and IP across SigninLogs, SecurityEvent, and DeviceProcessEvents.
3. Contain before eradicating: revoke active refresh tokens, disable the compromised account, or isolate the host via EDR before deleting artifacts.
4. Preserve evidence: export relevant logs and memory/disk artifacts before rebuilding.

## Detecting Brute-Force and Password Spray in KQL
Password spray attacks use a few common passwords across many accounts to avoid single-account lockout thresholds.
In Microsoft Sentinel, query `SigninLogs` for `ResultType != 0` grouped by `IPAddress` and `bin(TimeGenerated, 15m)` where `dcount(UserPrincipalName) >= 10`.
Mitigation: Require phishing-resistant MFA (FIDO2), block legacy authentication protocols, and enforce conditional access policies.
