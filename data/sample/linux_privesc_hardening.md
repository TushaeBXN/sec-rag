# Linux Privilege Escalation & Hardening Notes

## SUID Binaries and Capabilities
Files with the SUID bit set execute with the privileges of the file owner (often `root`). Misconfigured SUID binaries or Linux file capabilities like `cap_setuid+ep` on interpreters (e.g., Python or Perl) allow immediate root escalation.
Audit commands:
- Find SUID binaries: `find / -perm -4000 -type f 2>/dev/null`
- Inspect file capabilities: `getcap -r / 2>/dev/null`

## Sudoers Misconfigurations
Granting `NOPASSWD` sudo access to editors, pagers, or package managers (`vim`, `less`, `find`, `apt`) allows shell escapes to root.
Hardening: Use explicit command paths with fixed arguments, avoid `env_keep` for `LD_PRELOAD`, and audit with `sudo -l`.

## Cron Jobs and Writable PATH
Root cron jobs that invoke relative commands or scripts inside world-writable directories can be hijacked by dropping a malicious binary earlier in `PATH`.
Hardening: Always use absolute paths in `/etc/crontab`, restrict script permissions to `0700` owned by `root`, and monitor `/etc/cron*` with file integrity monitoring.
