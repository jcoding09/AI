# AI / GenAI Engineering Interview Preparation Roadmap
*(Synthesized from real PBC & Consulting interview experiences offering 20–27.5 LPA)*

---

## 🎯 Target Role & Interview Landscape Overview

This roadmap distills patterns from 6 real interview loops (**Healthcare MNC [27.5 LPA]**, **FICO [25 LPA]**, **UseReady [25 LPA]**, **Evalueserve [23 LPA]**, **PwC [21 LPA]**, and **Persistent Systems [20 LPA]**) for candidates transitioning into **AI / GenAI Engineering** roles.

### Typical Interview Loop Structure (3–4 Rounds)
1. **Round 1 – Screening / Technical + Problem Solving:** Resume & project walkthrough, GenAI/RAG/MCP fundamentals, Python/FastAPI, and 1 LeetCode Medium DSA problem.
2. **Round 2 – Deep Technical / System Design:** End-to-end scalable RAG & Multi-Agent System Design, architectural trade-offs, live API/schema implementation, and LLMOps.
3. **Round 3 – Hiring Manager / VP / Behavioural:** Deep dive into production challenges, ownership, architectural decision-making, and cultural fit.
4. **Round 4 – HR / HRBP Discussion:** Role expectations, cultural alignment, and CTC negotiation.

---

## 🗺️ Phase-by-Phase Study Roadmap

### Phase 1: Python, Backend Engineering & DSA Foundations
*Appeared in: FICO, Evalueserve, UseReady, PwC*

* **Core Python & OOP:**
  * Solid grasp of Python internals, memory management, decorators, generators, async/await, and Object-Oriented Programming principles.
* **Backend APIs & Validation:**
  * **FastAPI & REST APIs:** Designing clean, asynchronous, production-grade endpoints (e.g., building a live chunking & embedding API endpoint during an interview).
  * **Pydantic:** Strict data validation, custom validators, serialization/deserialization, and structured output schemas for LLMs.
* **Data Structures & Algorithms (DSA):**
  * Target **LeetCode Medium** proficiency.
  * High-frequency topics: **HashMaps**, **Strings**, and **Arrays** (e.g., medium-level string manipulation and HashMap problems).

---

### Phase 2: Core ML, Deep Learning & GenAI Fundamentals
*Appeared in: Healthcare MNC, Evalueserve, UseReady*

* **ML & DL Basics:**
  * Supervised vs. unsupervised learning, loss functions, overfitting/regularization, neural network basics, and handling/preprocessing data in AI pipelines.
* **Transformer Architecture:**
  * Self-attention & multi-head attention mechanisms, positional encodings, encoder vs. decoder vs. encoder-decoder architectures.
* **LLM Mechanics:**
  * Tokenization (BPE, WordPiece), embeddings, context windows, temperature/top-p sampling, inference optimization, and inherent model limitations (hallucinations, knowledge cutoffs).

---

### Phase 3: Production Retrieval-Augmented Generation (RAG)
*Appeared in: Healthcare MNC, FICO, Persistent Systems, UseReady, PwC*

> **Key Takeaway:** Do not just memorize RAG concepts—be ready to justify architectural trade-offs at **every single stage** from ingestion to generation.

* **Data Ingestion & Chunking:**
  * Document parsing strategies; fixed-size, recursive character, semantic, and document-structure-aware chunking (and how chunk size/overlap affects recall vs. precision).
* **Embeddings & Vector Databases:**
  * Selecting embedding models (dimensionality, domain fit, latency) and indexing/querying vector databases (HNSW, IVF, metadata filtering).
* **Advanced Retrieval & Optimization:**
  * **Hybrid Search:** Combining dense vector search with sparse keyword search (BM25).
  * **Reranking:** Cross-encoder rerankers to boost top-k context precision.
  * **Query Transformation:** HyDE, query expansion, and sub-query decomposition.
* **RAG Evaluation:**
  * Measuring retrieval quality (Recall@K, MRR, NDCG) and generation quality (faithfulness, answer relevance, context precision—e.g., RAGAS metrics).

---

### Phase 4: Agentic AI, Multi-Agent Systems & MCP
*Appeared in: All 6 Companies (Healthcare MNC, FICO, Evalueserve, Persistent Systems, UseReady, PwC)*

* **Tool & Function Calling:**
  * How LLMs invoke external tools, schema design for tool definitions, error handling, and retry loops.
* **Model Context Protocol (MCP):**
  * Core architecture (hosts, clients, servers, resources, tools, prompts).
  * Practical use cases for standardizing context and tool integrations.
  * **Crucial Comparison:** How MCP differs from traditional function/tool calling (standardization, decoupling tool servers from model providers, dynamic discovery).
* **Orchestration Frameworks:**
  * **LangChain vs. LangGraph:** Be prepared to explain architectural differences (linear/DAG chains vs. cyclic state machines), state management, persistence/checkpointing, and human-in-the-loop workflows.
  * **Cloud Agentic Frameworks:** Familiarity with managed agentic runtimes such as **AWS AgentCore**.
* **Multi-Agent Design Patterns:**
  * Supervisor/router patterns, hierarchical agents, collaborative handoffs, shared vs. isolated state, and preventing infinite agent loops.
* **Specialized Modality – Voice Agents (Bonus/Domain-Specific):**
  * Real-time voice-based chatbot architecture (STT -> LLM -> TTS latency budgets) and **barge-in handling** (interrupting agent speech cleanly when the user speaks).

---

### Phase 5: AI System Design (Scale, Latency & Cost)
*Appeared in: Healthcare MNC, FICO, Evalueserve, Persistent Systems, UseReady*

* **Designing RAG & Agents for Millions of Users:**
  * Horizontal scaling of stateless API tiers, async task queues for ingestion, sharding/partitioning vector indices, and rate limiting.
* **Latency & Concurrency Optimization:**
  * Streaming responses (SSE/WebSockets), semantic caching (Redis/vector cache), parallel tool execution, and connection pooling.
* **AI Gateway Architecture:**
  * Centralized routing across multiple LLM providers, fallback/failover handling, token rate-limiting, unified auth, and cost tracking.
* **Cost Optimization:**
  * Model routing (small models for classification/routing, frontier models for complex reasoning), prompt caching, and token budget management.

---

### Phase 6: Production AI, LLMOps & AIOps
*Appeared in: Healthcare MNC, FICO, UseReady*

* **Guardrails & Security:**
  * Input/output guardrails (PII masking, prompt injection defense, jailbreak detection, topic/content filtering) and hallucination mitigation strategies.
* **Observability & Monitoring:**
  * Distributed tracing for multi-step LLM/agent calls, tracking token usage, latency percentiles (P50/P95/P99), error rates, and drift.
* **Governance & Continuous Evaluation:**
  * Audit logging, RBAC for data/tools, prompt versioning, offline golden-dataset regression testing, and online feedback loops.

---

### Phase 7: Cloud Deployment & Project Storytelling
*Appeared in: All 6 Companies*

* **Cloud AI Ecosystem:**
  * Deploying containerized AI microservices and leveraging cloud AI services (e.g., AWS Bedrock, AWS AgentCore, SageMaker, managed vector stores).
* **Mastering Your Project Narrative:**
  * Prepare **2–3 end-to-end projects** with complete architectural clarity:
    1. **Problem & Business Impact:** Why was AI needed?
    2. **End-to-End Architecture:** Data flow from ingestion -> retrieval/agents -> guardrails -> UI/API.
    3. **Trade-offs & Decisions:** Why LangGraph over LangChain? Why hybrid search? Why a specific vector DB or model?
    4. **Production Bottlenecks:** Concrete challenges faced (latency spikes, hallucinations, chunking edge cases) and how you solved them.

---

## ✅ Pre-Interview Readiness Checklist

- [ ] **DSA & Coding:** Solved 50+ LeetCode Medium problems focusing on Strings, HashMaps, and Arrays in Python.
- [ ] **Live Coding:** Can build a working FastAPI endpoint with Pydantic models for document chunking and embedding generation from scratch.
- [ ] **RAG Mastery:** Can whiteboard an end-to-end RAG system and defend every trade-off (chunking, hybrid search, reranking, evaluation).
- [ ] **Agentic & MCP:** Can design a multi-agent workflow in LangGraph and explain MCP architecture vs. standard tool calling.
- [ ] **System Design:** Can design a multi-million-user AI system incorporating an AI Gateway, semantic caching, guardrails, and observability.
- [ ] **Project Defense:** Practiced explaining 2+ real projects with concrete metrics, failures, and architectural trade-offs.
