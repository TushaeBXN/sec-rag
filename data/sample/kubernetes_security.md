# Kubernetes & Container Security Hardening

## Non-Root Containers and Dropped Capabilities
Running containers as UID 0 increases the blast radius of any container escape or volume mount misconfiguration.
Hardening in Pod `securityContext`:
- Set `runAsNonRoot: true` and an explicit non-zero `runAsUser`
- Set `readOnlyRootFilesystem: true`
- Set `allowPrivilegeEscalation: false`
- Drop all Linux capabilities (`capabilities.drop: ["ALL"]`) and only add back what is strictly needed.

## Network Policies and Supply Chain Scanning
By default, Kubernetes allows all pod-to-pod traffic across namespaces. Apply a default-deny `NetworkPolicy` for ingress and egress in every production namespace, then allow only explicit service-to-service paths.
In CI/CD, scan container images for CVEs with Trivy, validate Terraform and Kubernetes manifests with Checkov, and pin base images by SHA-256 digest rather than mutable `:latest` tags.
