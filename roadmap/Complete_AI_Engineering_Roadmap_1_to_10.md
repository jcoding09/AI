# From SBC to PBC: AI / GenAI / Agentic AI Engineer Preparation Roadmap

> **Overview:** This roadmap is designed for engineers transitioning from service-based companies (SBC) to product-based companies (PBC), targeting **AI Engineer**, **GenAI Engineer**, **LLM Engineer**, and **Agentic AI Engineer** roles.

---

## 1. Python, DSA and Backend Development
Don't skip programming fundamentals just because you're targeting AI roles.

* **Python:** OOP, decorators, generators, exception handling, `async`/`await`, multithreading, and multiprocessing.
* **DSA:** Arrays, strings, HashMaps, two pointers, sliding window, stacks, queues, binary search, and basic trees.
* **Backend:** FastAPI, REST APIs, WebSockets, Pydantic, authentication, and SQL.
* **Core Skills:** Understand API design, request validation, error handling, and asynchronous processing.

### Resources
* [NeetCode Roadmap](https://neetcode.io/roadmap)
* [LeetCode](https://leetcode.com/)
* [FastAPI Documentation](https://fastapi.tiangolo.com/)
* [Codebasics](https://codebasics.io/)

---

## 2. ML, DL, NLP and Transformers
You don't need to become an ML researcher for most GenAI engineering roles, but you should understand the fundamentals behind the models you're working with.

* Supervised and unsupervised learning.
* Classification, regression, and evaluation metrics.
* Neural networks and backpropagation.
* NLP fundamentals and tokenization.
* Attention mechanism and self-attention.
* Transformer architecture, encoder-decoder models, and embeddings.
* Basic understanding of model training and fine-tuning.

### Resources
* [Krish Naik (YouTube)](https://www.youtube.com/@krishnaik06)
* [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course)
* [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

## 3. Generative AI and LLM Fundamentals
This is where you start getting into the core of GenAI engineering.

* LLM architecture and how models generate responses.
* Tokenization, embeddings, and context windows.
* Prompt engineering and structured outputs.
* Function calling and tool calling.
* Temperature, top-p, and inference parameters.
* Fine-tuning, LoRA, and QLoRA basics.
* Model comparison based on latency, cost, context length, and response quality.
* Work with models from OpenAI, Anthropic, Google, Meta, and AWS Bedrock.

### Resources
* [Hugging Face](https://huggingface.co/)
* [OpenAI Cookbook](https://cookbook.openai.com/)
* [Anthropic Engineering](https://www.anthropic.com/engineering)

---

## 4. RAG (Retrieval-Augmented Generation)
RAG is one of the most important areas for enterprise GenAI applications. Don't stop after building a basic PDF chatbot.

### Focus Areas
* Document ingestion, parsing, and preprocessing.
* Chunking strategies: fixed-size, recursive, semantic, and structural.
* Embeddings and vector databases.
* Similarity search, metadata filtering, and hybrid search.
* Reranking and query transformation.
* Advanced RAG and multi-query retrieval.
* **Evaluation:** precision, recall, MRR, faithfulness, and answer relevance.
* **Security:** tenant isolation, access control, and PII masking.
* Understand how to design RAG systems for thousands or millions of documents.

### Resources
* [LangChain](https://python.langchain.com/)
* [LlamaIndex](https://docs.llamaindex.ai/)
* [RAGAS](https://docs.ragas.io/)
* [Qdrant](https://qdrant.tech/documentation/)

---

## 5. Agentic AI, LangGraph, Multi-Agent Systems and MCP
Give this section special attention if you're targeting Agentic AI or GenAI engineering roles. Understand when an agent is actually needed—not every workflow needs an LLM making decisions at every step.

### Topics to Cover
* Difference between deterministic workflows and agentic workflows.
* AI agents, reasoning, planning, and tool execution.
* ReAct pattern and function calling.
* Single-agent vs. multi-agent architectures.
* Supervisor-worker architecture and agent orchestration.
* Agent memory, state management, and context handling.
* **LangChain and LangGraph:** state, nodes, edges, conditional edges, checkpointing, and human-in-the-loop.
* **MCP (Model Context Protocol):** clients, servers, tools, resources, prompts, and security.
* Agent-to-agent communication and A2A protocol.
* Error handling, retries, permissions, tool validation, and execution limits.
* Agent evaluation, tracing, and observability.

*(You can also explore CrewAI, AutoGen, Google ADK, and AWS Bedrock AgentCore. Don't try to learn every framework—focus on understanding the concepts and why you would choose one approach over another.)*

### Resources
* [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
* [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
* [CrewAI](https://docs.crewai.com/)
* [Google ADK](https://google.github.io/adk-docs/)
* [A2A Protocol](https://github.com/google/A2A)
* [Anthropic: Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)

---

## 6. LLMOps, Evaluation, Security and Observability
Building a working demo is one thing. Making it reliable enough for production is another.

* LLM evaluation and benchmarking.
* Prompt and model version management.
* Tracing and monitoring agent execution.
* Hallucination detection and groundedness evaluation.
* Prompt injection and jailbreak protection.
* PII detection and masking.
* Guardrails, access control, and secure tool execution.
* Latency and token cost optimization.
* Retries, timeouts, circuit breakers, and fallback mechanisms.

### Resources
* [Langfuse](https://langfuse.com/docs)
* [Arize Phoenix](https://docs.arize.com/phoenix)
* [OpenTelemetry](https://opentelemetry.io/docs/)

---

## 7. AI System Design
This is particularly important once you start interviewing for experienced roles.

### Practice Designing Systems
* **Enterprise RAG platforms** handling millions of documents.
* **Multi-agent research and automation** systems.
* **Enterprise document processing** platforms.
* **Voice-enabled AI assistants**.
* **Customer support automation** platforms.
* **Agentic workflows** involving external APIs and databases.

### Core Concepts
Understand scalability, caching, queues, streaming, model routing, security, observability, fault tolerance, and cost optimization.

### Resources
* [AI System Design Interview](https://github.com/ombharatiya/ai-system-design-guide)
* [Awesome LLM System Design](https://github.com/neurarch-ai/awesome-llm-system-design)
* [Chip Huyen](https://huyenchip.com/blog/)
* [Eugene Yan](https://eugeneyan.com/writing)
* [Full Stack Deep Learning](https://fullstackdeeplearning.com/)

---

## 8. Cloud, Deployment and Infrastructure
Try to deploy your applications instead of keeping everything on your local machine.

### AWS Focus Areas
* **Core Services:** S3, Lambda, API Gateway, ECS, SQS, IAM, and CloudWatch.
* **AI Services:** Amazon Bedrock and model integration.
* **Agentic Infrastructure:** Bedrock AgentCore and its agent runtime capabilities.
* **DevOps:** Docker, CI/CD, and basic Infrastructure as Code (IaC).

*(You can explore Azure or GCP depending on the roles you're targeting.)*

### Resources
* [AWS Documentation](https://docs.aws.amazon.com/)
* [AWS Samples](https://github.com/aws-samples)
* [Docker Documentation](https://docs.docker.com/)

---

## 9. Projects You Should Build
Rather than building ten basic chatbots, build **two or three projects** that demonstrate actual engineering skills.

### Project Ideas
* **Enterprise RAG Platform:** Document ingestion, hybrid retrieval, reranking, metadata filtering, evaluation, and access control.
* **Multi-Agent Research Assistant:** Multiple specialized agents coordinated by a supervisor to research, analyze, and generate reports.
* **Agentic Document Automation:** Extract information, validate documents, call external tools, and route uncertain cases for human approval.
* **Voice AI Assistant:** Real-time audio streaming, speech-to-text, LLM integration, tool calling, and text-to-speech.
* **Customer Support Agent:** Integrate APIs, databases, knowledge bases, and escalation workflows.

### Engineering Standards
Make sure your projects have proper backend APIs, error handling, logging, evaluation, and deployment. Be ready to explain every architectural decision you made.

---

## 10. Suggested Preparation Timeline
If you're preparing consistently alongside your job, here's a rough six-month plan:

* **Month 1:** Python, DSA, FastAPI, and backend fundamentals.
* **Month 2:** ML/DL basics, NLP, Transformers, and LLM fundamentals.
* **Month 3:** RAG, embeddings, vector databases, and evaluation.
* **Month 4:** Agentic AI, LangGraph, MCP, and multi-agent systems.
* **Month 5:** LLMOps, security, cloud deployment, and AI system design.
* **Month 6:** Build projects, revise concepts, and practice interviews.

*(You can adjust this based on your existing experience. Don't rush through topics just to finish the roadmap.)*

---

## Key Takeaways from Preparation
* **Don't ignore Python and DSA** just because you're targeting AI roles.
* **Don't become dependent on a single framework.** Understand the underlying concepts.
* **Learn when to use a deterministic workflow** and when an agent is actually required.
* **Understand RAG beyond basic vector similarity search.**
* **Be thorough with your own projects.** Interviewers can go very deep into architecture, trade-offs, and production challenges.
* **Don't focus only on building demos.** Learn deployment, evaluation, security, and observability as well.
* **Practice explaining your projects clearly.** Knowing something and communicating it well during an interview are two different skills.

> **Biggest Takeaway:** Don't prepare just to become someone who knows how to call an LLM API. Prepare to become an engineer who can design, build, deploy, evaluate, and maintain reliable AI systems.
