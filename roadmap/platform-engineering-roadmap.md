# Platform Engineering & DevOps Roadmap

> **START — Personalized Setup**  
> *Choose your experience level and goals before beginning.*

---

## Core Foundation Modules (Modules 1–11)

### Module 1: Linux Foundations
*The skin every tool runs on*

- [ ] The Shell & Navigation
- [ ] Pipes & Redirection
- [ ] File Permissions
- [ ] Users, Groups & sudo
- [ ] Processes & Signals
- [ ] systemd Services
- [ ] Cron & Scheduled Jobs
- [ ] Ports, IPs & DNS
- [ ] Firewalls
- [ ] Shell Scripting Basics
- [ ] Debugging Failing Commands

---

### Module 2: Git & Version Control
*The substrate everything else assumes*

- [ ] How Git Stores Things
- [ ] Branching & Merging
- [ ] Rebase vs Merge
- [ ] Pull Request Workflow
- [ ] Trunk-Based Development
- [ ] Branch Protection & CODEOWNERS

---

### Module 3: CI/CD with GitHub Actions
*Automate everything between push and deploy*

- [ ] Workflow Anatomy
- [ ] Triggers & Events
- [ ] Jobs, Steps & Runners
- [ ] Secrets & GitHub OIDC
- [ ] Caching Builds
- [ ] Matrix Builds
- [ ] Reusable Workflows
- [ ] Custom Actions

---

### Module 4: Docker & Containers
*From 'works on my machine' to portable artifacts*

- [ ] What a Container Actually Is
- [ ] Namespaces & cgroups
- [ ] Writing a Dockerfile
- [ ] Layer Caching
- [ ] Multi-Stage Builds
- [ ] Distroless & Image Size
- [ ] Running as Non-Root
- [ ] Vulnerability Scanning
- [ ] Docker Compose

---

### Module 5: AWS Core Services
*Your production environment*

- [ ] VPCs & Subnets
- [ ] Route Tables & NAT
- [ ] Security Groups vs NACLs
- [ ] IAM Users vs Roles
- [ ] IAM Policies & Trust
- [ ] Least Privilege in Practice
- [ ] ECR for Images
- [ ] S3 for Object Storage
- [ ] EKS at a Glance

---

### Module 6: Terraform & Infrastructure as Code
*Infrastructure that lives in a Git repo*

- [ ] Why Infrastructure as Code
- [ ] Providers & Resources
- [ ] plan and apply
- [ ] Terraform State
- [ ] Variables & Outputs
- [ ] Locals & Data Sources
- [ ] Modules
- [ ] Remote State & Locking
- [ ] Terraform in CI

---

### Module 7: Kubernetes Fundamentals
*Deploy and run your application*

- [ ] Why Kubernetes
- [ ] Cluster Architecture
- [ ] Pods
- [ ] Deployments & ReplicaSets
- [ ] Services
- [ ] Ingress
- [ ] ConfigMaps
- [ ] Secrets
- [ ] Requests & Limits
- [ ] Liveness & Readiness Probes
- [ ] Rolling Updates
- [ ] Horizontal Pod Autoscaler
- [ ] Debugging with kubectl
- [ ] When Pods Don't Start

---

### Module 8: Observability Basics
*Know before your users do*

- [ ] Metrics, Logs & Traces
- [ ] Prometheus Architecture
- [ ] PromQL Essentials
- [ ] Grafana Dashboards
- [ ] The RED Method
- [ ] The USE Method
- [ ] Alerting Basics
- [ ] Alertmanager Routing

---

### Module 9: Helm & Kustomize
*Packaging Kubernetes for real teams*

- [ ] Why Helm Exists
- [ ] Chart Anatomy
- [ ] Templating in Practice
- [ ] Chart Dependencies
- [ ] Helm Hooks
- [ ] Kustomize Basics
- [ ] Helm vs Kustomize

---

### Module 10: Argo CD & GitOps
*Git is the source of truth*

- [ ] GitOps Principles
- [ ] Installing Argo CD
- [ ] Applications & Projects
- [ ] Sync Policies
- [ ] Multi-Environment Patterns
- [ ] Argo Image Updater
- [ ] Progressive Delivery

---

### Module 11: Supply Chain & Secrets
*Sign, scan, and secure the path to prod*

- [ ] What an SBOM Is
- [ ] Image Signing with Cosign
- [ ] SLSA Levels
- [ ] External Secrets Operator
- [ ] AWS Secrets Manager & SSM
- [ ] Sealed Secrets
- [ ] Policy as Code

---

## Optional Track: Site Reliability Engineering (SRE)

### Module 12: SLOs & Error Budgets *(Optional · SRE)*
*The math of reliability*

- [ ] Reliability as a Product
- [ ] Defining SLIs
- [ ] Setting SLOs
- [ ] Error Budgets
- [ ] Burn-Rate Alerting
- [ ] Toil & The Toil Budget
- [ ] Capacity Planning Basics

---

### Module 13: Advanced Observability *(Optional · SRE)*
*Tracing, logging & correlation at scale*

- [ ] OpenTelemetry Overview
- [ ] Distributed Tracing
- [ ] Log Aggregation with Loki
- [ ] Structured Logging
- [ ] Metric, Log & Trace Correlation
- [ ] Service Level Dashboards

---

### Module 14: Incident Response & Reliability *(Optional · SRE)*
*Run on-call without burning out*

- [ ] On-Call Done Right
- [ ] Severity & Escalation
- [ ] The Incident Commander Role
- [ ] Runbooks & Playbooks
- [ ] Blameless Postmortems
- [ ] Chaos Engineering Intro

---

## Optional Track: Platform Engineering

### Module 15: Internal Developer Platforms *(Optional · Platform Engineering)*
*Platform as a product, not a project*

- [ ] What Is an Internal Developer Platform
- [ ] Platform as a Product
- [ ] Golden Paths
- [ ] Paved Roads vs Sand
- [ ] Backstage Overview
- [ ] Service Catalogs

---

### Module 16: Self-Service Infrastructure *(Optional · Platform Engineering)*
*Let engineers ship without filing a ticket*

- [ ] Crossplane vs Terraform
- [ ] Backstage Software Templates
- [ ] Self-Service Environments
- [ ] Multi-Tenancy on Kubernetes
- [ ] Cluster API
- [ ] Cost Awareness with Kubecost

---

### Module 17: Developer Experience *(Optional · Platform Engineering)*
*Measure what makes engineers fast*

- [ ] DORA Metrics
- [ ] The SPACE Framework
- [ ] Inner Loop vs Outer Loop
- [ ] Measuring Platform Adoption
- [ ] Docs as a Product

---

> **PRODUCTION READY**
