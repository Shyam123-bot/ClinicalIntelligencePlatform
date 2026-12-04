Clinical Trial Operations Intelligence Platform
Repository blueprint for Codex and human contributors. A production-oriented, evidence-grounded, multi-agent system for investigating clinical trial laboratory operations. This README distinguishes the envisioned target from the existing starter implementation.

0. Read this first — project status and engineering contract
**Current checkout.** The first data milestone implements ten PostgreSQL tables across the clinical, logistics and operations schemas, a reproducible synthetic fixture, a specimen-level timing view, daily KPIs, and a baseline anomaly detector. See section 15 for setup and queries. The SQLite demo described in the original blueprint belongs to a separate starter.

Goal: Evolve that demo into an auditable end-to-end investigation platform with four primary agent roles, production-shaped data, hybrid retrieval, hybrid verification, persistent workflows, safe deployment, and a repeatable evaluation harness.

Working principles for Codex
1. Inspect the actual repository before making edits. Treat this README as product/architecture requirements, not evidence that corresponding code exists.
2. Deliver one small, tested, end-to-end vertical slice at a time; avoid implementing all components in one giant patch.
3. Use Python throughout. Prefer typed code, Pydantic contracts, SQL parameterization, pytest, readable modules, and explicit errors.
4. All data is fabricated/synthetic; do not use real patient information, protected health information, real secrets, or live clinical system access.
5. Agents may choose investigations; deterministic Python/SQL must compute facts. Never infer causation from correlation without adequate evidence.
6. Do not invent performance, user, impact, or evaluation metrics. The 90% investigation-success and 3× faster-RCA figures are aspirational targets until independently benchmarked.
7. After each milestone, show files changed, exact commands executed, test results, limitations, and a concise explanation of relevant agentic concepts.
1. Business problem and customer
Customer: Clinical operations analysts/managers at a laboratory services organization coordinating pharmaceutical-sponsored studies across participating clinical sites, laboratories, and logistics providers.

Problem: Delayed laboratory results, missing/rejected specimens, courier failures, missed collection windows, and protocol/operational deviations are hard to investigate. Evidence is fragmented across laboratory information systems, clinical operations databases, courier tracking events, SOPs, protocols, and incident narratives. Analysts manually reconcile records, compare time windows, and document causes. This increases time-to-understanding, operational cost, and the chance of unsupported or inconsistent conclusions.

Product: Given a question or a detected anomaly, the platform plans a bounded investigation, calls approved data-access tools, searches clinical documents, measures anomalies, generates competing hypotheses, verifies the supporting evidence, and returns an auditable root-cause analysis (RCA) report. It must explicitly say inconclusive when evidence is insufficient.

Canonical query:
“Why did average laboratory turnaround time increase at Site 104 in October 2026 compared with September?”

Other eventual queries: why are expected results missing, why do specimen rejections spike, which stage caused increased turnaround, which courier disruption affected a site, whether a documented SOP/protocol change coincided with a delay.

Not in scope: Autonomous clinical diagnosis, treatment recommendations, unreviewed corrective actions in regulated systems, unrestricted SQL execution, and fabricating answers or statistical evidence.
2. One canonical master architecture
This is the agreed target logical diagram, combining the user/API, investigation flow, data/retrieval, and production infrastructure perspectives.
```mermaid
flowchart TB
    USER["Clinical Operations User"]
    API["FastAPI Gateway<br/>Authentication · RBAC · Request Validation"]
    QUEUE["Async Job Queue<br/>Investigation ID · Status · Timeout"]
    SUP["LangGraph Supervisor Agent<br/>LLM Planning · Tool Routing · Replanning"]
    STATE[("Investigation State<br/>PostgreSQL Checkpoints")]

    subgraph AGENTS["MULTI-AGENT INVESTIGATION LAYER"]
        direction LR
        SQL["SQL Analysis Agent<br/>Operational metrics · Joins · Trends"]
        RAG["Document RAG Agent<br/>Cross-document retrieval · Citations"]
        ANOM["Anomaly Analysis Agent<br/>Statistical anomalies · Temporal patterns"]
    end

    subgraph TOOLS["SECURE TOOLS & DATA ACCESS"]
        direction LR
        ST["Read-only SQL Tools<br/>Parameterized Queries"]
        RT["Hybrid Retrieval<br/>BM25 + Vector + RRF + Reranker"]
        PT["Python Analytics<br/>Pandas · Statistical Tests"]
    end

    subgraph DATA["CLINICAL DATA & KNOWLEDGE"]
        direction LR
        DB[("Clinical Operations DB<br/>Specimens · Results · Shipments")]
        VDB[("Qdrant Vector Index<br/>Embeddings + Metadata")]
        DOCS[("Document Storage<br/>Protocols · SOPs · Incidents")]
    end

    AGG["Evidence Aggregator — Python<br/>Normalize · Deduplicate · Preserve Source IDs"]
    HYP["Hypothesis Generator — LLM<br/>Rank Causes · Identify Missing Evidence"]
    NUM["Deterministic Verifier — Python<br/>Arithmetic · Dates · Provenance · Scope"]
    SEM["Semantic Verifier — LLM<br/>Claim Support · Contradictions · Uncertainty"]
    GATE{"Sufficient Verified Evidence?"}
    WRITER["RCA Report Generator — LLM<br/>Findings · Citations · Recommendations"]
    VALID["Final Validator — Python<br/>Schema · Numeric Claims · Citation IDs"]
    FINAL["Final RCA Report<br/>Verified Findings / Inconclusive Findings"]
    OBS["Observability & Evaluation<br/>LangSmith / OpenTelemetry · Latency · Cost · Success Rate"]

    USER --> API --> QUEUE --> SUP
    SUP <--> STATE
    SUP --> SQL
    SUP --> RAG
    SUP --> ANOM
    SQL --> ST --> DB
    RAG --> RT
    RT --> VDB
    RT --> DOCS
    ANOM --> PT --> DB
    SQL --> AGG
    RAG --> AGG
    ANOM --> AGG
    AGG --> HYP
    HYP --> NUM
    HYP --> SEM
    NUM --> GATE
    SEM --> GATE
    GATE -->|"Insufficient: Replan within budget"| SUP
    GATE -->|"Sufficient"| WRITER
    GATE -->|"Budget exhausted"| WRITER
    WRITER --> VALID --> FINAL
    FINAL --> API
    SUP -.-> OBS
    SQL -.-> OBS
    RAG -.-> OBS
    ANOM -.-> OBS
    NUM -.-> OBS
    SEM -.-> OBS
    VALID -.-> OBS

    classDef agent fill:#ede9fe,stroke:#7c3aed,color:#5b21b6
    classDef data fill:#d1fae5,stroke:#059669,color:#065f46
    classDef verification fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef interface fill:#dbeafe,stroke:#2563eb,color:#1e40af
    class SUP,SQL,RAG,ANOM,HYP,SEM,WRITER agent
    class STATE,DB,VDB,DOCS data
    class NUM,GATE,VALID verification
    class API,QUEUE,AGG interface
```
Architectural clarification: There are four primary agent roles: one supervisor and three specialists. Hypothesis generation, semantic verification, and report writing are LLM-powered nodes, not automatically additional autonomous agents. Evidence aggregation, numeric/provenance checks, and final output validation are deterministic components. The supervisor need not call all three specialists for every investigation; independent tasks may run in parallel.
3. Detailed end-to-end investigation scenario
All values here are illustrative synthetic data. They are not measured project results.
1. Submission and authorization. Manager submits {study_id, site_id: 104, period: 2026-10, compare_to: 2026-09, question}. FastAPI authenticates the user, verifies study/site entitlement, validates inputs, creates an investigation ID, enqueues work, and returns a status handle.
2. Supervisor planning. LangGraph LLM planner decomposes the problem: compare total turnaround; isolate transport versus lab processing; examine date of change; locate incident/SOP evidence; test competing root causes. Plan is structured and bounded by allowed tools and cost/time limits.
3. SQL specialist. Executes permitted parameterized read-only queries/views. Example illustrative monthly average: collection-to-result 48h → 72h; collection-to-lab receipt 24h → 48h; lab receipt-to-result 24h → 24h. Preserve cohorts, time ranges, sample sizes, units, exclusions, and query/source references.
4. Document RAG specialist. Hybrid-retrieves incident records, courier SOPs, and operational reports scoped to authorized study/site. Example fictional incident: courier pickup schedule changed on October 7. Return exact snippets, document IDs, version IDs, page/section references and timestamps.
5. Anomaly specialist. Uses Python/SQL to compare daily trends to historical baseline, detect possible onset, identify whether the shift is unusual versus peer sites, and flag data-quality caveats. Statistical calculation is deterministic even if an LLM chooses which analyses to run.
6. Evidence aggregation. Normalizes findings into structured immutable-source references, deduplicates repeated records, detects conflicting timestamps, and records provenance. Do not merge away contradictory evidence.
7. Hypothesis generation. LLM proposes, for example: (H1) courier pickup/dispatch disruption, (H2) lab backlog, (H3) changes in specimen collection requirements. Each hypothesis specifies required supporting and falsifying evidence and missing data.
8. Hybrid verification. Python recomputes arithmetic, checks scopes/dates/identifiers and source existence; LLM/NLI-style semantic checking assesses support, contradiction and ambiguity for textual claims. An incident coinciding with a time increase is not sufficient to prove it caused the increase.
9. Replanning. If causality remains uncertain, supervisor asks for a narrower query (e.g. missed cutoff rates before and after the change, shipment-level event timestamps, courier comparison). The loop is limited by max steps, tool calls, elapsed time, and budget. When exhausted, report uncertainty rather than forcing a conclusion.
10. RCA report. LLM writes from the verified claim registry only; final Python validator enforces schema and source citations and recomputes numerical assertions. Analyst receives findings, leading hypotheses, opposing evidence, unknowns, and recommended human-reviewed next steps.
11. Audit trail. Preserve investigation ID, requester authorization context, tool inputs/outputs with redaction, evidence versions, model/prompt versions, timestamps, verification results, traces, and final report.
Example outcome (synthetic)
- Observed: average TAT rises from 48 to 72 hours (+50%) in the illustrative dataset.
- Decomposition: transit +24h, lab processing unchanged.
- Incident record: courier pickup procedure changed around onset.
- Follow-up evidence: missed same-day dispatch rates are elevated after the change.
- Finding: pickup/dispatch disruption is the leading supported hypothesis, not unqualified proof that it was the sole cause.
4. Scope and boundaries: where reasoning stops and code begins
Component	LLM?	Responsibilities
Supervisor	Yes	Plan, route, decide what additional investigation would be useful
SQL agent	Yes for tool selection	Choose approved tools; SQL computes metrics
RAG agent	Yes for query strategy	Select retrieval queries and synthesize evidence; search implementation is deterministic
Anomaly agent	Optional	Choose analyses; Python/SQL computes distributions and tests
Aggregator	No	Normalize, retain provenance, reconcile schema and deduplicate
Hypothesis generator	Yes	Generate competing explanations and evidence requests
Numeric/provenance verifier	No	Recalculate, validate scope, validate cited IDs and dates
Semantic verifier	Yes	Determine textual entailment, contradiction, uncertainty (fallible)
RCA writer	Yes	Human-readable report from approved facts; abstain when uncertain
Final validator	No	Enforce report schema, cited evidence, numerical consistency


Agent versus node: A single LLM structured-output call is an LLM node; an autonomous agent can select actions/tools and iterate toward a goal. Do not inflate agent count by labeling every component an agent.
5. Data architecture: what is stored where
Build first: one PostgreSQL instance/database, with logical schemas; no five-database setup required. Start with a few realistic records, then scale synthetic data. The existing SQLite starter may remain until migration is justified.
Location	Purpose	When
PostgreSQL clinical schema	Studies, sites, specimens, test orders/results	Foundation
PostgreSQL logistics schema	Couriers, shipments, shipment-specimen mapping, tracking events	Foundation
PostgreSQL operations schema	Incidents, anomaly detections, investigation metadata and findings	Foundation / next
PostgreSQL system schema	Evidence references, audit records, tool execution metadata	Workflow hardening
LangGraph PostgreSQL checkpointer	Durable workflow checkpoints (library-managed tables)	Durable investigations
Object store (Azure Blob or S3)	Original protocols, SOPs, incident PDFs and versions	RAG phase
Qdrant and BM25 index	Filtered document chunks, vectors, lexical index, source pointers	RAG phase
Analytical materialized views / warehouse	Historical metrics and high-volume aggregate analysis	Start with PG views; separate later if justified
Separate test-only ground-truth files/schema	Labeled root causes and expected outcomes, inaccessible to agents	Evaluation


Proposed operational relational schema (target, not yet implemented)
clinical
- studies(study_id PK, sponsor_id, protocol_id, protocol_version, status, ...)
- sites(site_id PK, study_id FK, country, timezone, active_from, active_to, ...) — scope IDs appropriately to avoid cross-study leakage.
- specimens(specimen_id PK, study_id FK, site_id FK, collected_at, specimen_type, status, ...)
- lab_tests(test_id PK, test_code, test_name, ...)
- test_orders(order_id PK, specimen_id FK, test_id FK, ordered_at, status, ...)
- lab_results(result_id PK, order_id FK, specimen_id FK, received_at, resulted_at, status, ...)
logistics
- couriers(courier_id PK, name, ...)
- shipments(shipment_id PK, courier_id FK, origin_site_id FK, shipped_at, delivered_at, status, ...)
- shipment_specimens(shipment_id FK, specimen_id FK, PK(shipment_id, specimen_id)) — a shipment may contain multiple specimens; avoid one-specimen-per-shipment assumption.
- shipment_events(event_id PK, shipment_id FK, event_type, occurred_at, recorded_at, location, source_event_id, ...) — preserve late and out-of-order events.
operations
- incidents(incident_id PK, study_id, site_id, shipment_id NULL, type, occurred_at, narrative, status, ...)
- detection_runs(detection_run_id PK, detector_version, started_at, completed_at, source_snapshot, ...)
- detected_anomalies(anomaly_id PK, detection_run_id FK, study_id, site_id, metric, baseline_window, evaluation_window, sample_size, baseline_value, observed_value, severity, status, ...)
- investigations(investigation_id PK, requester_id, study_id, site_id, question, status, created_at, updated_at, ...)
- investigation_findings(finding_id PK, investigation_id FK, hypothesis, verdict, rationale, ...)
system
- evidence_records(evidence_id PK, investigation_id, source_type, source_id, source_version, study_id, site_id, retrieved_at, ...)
- tool_executions(execution_id PK, investigation_id, tool_name, sanitized_args, status, latency_ms, error_code, ...)
- audit_events(event_id PK, actor_id, action, resource_id, occurred_at, ...)
- Use the LangGraph checkpointer's own schema for checkpoints; do not invent manual checkpoint tables if the framework manages them.
Data modeling requirements
- Timestamp conventions: store UTC with timezone; retain source-site timezone and calculate operational day/cutoffs in the appropriate timezone.
- Turnaround time (TAT): resulted_at − collected_at for completed eligible orders/specimens; define cohort, status exclusions and multi-test aggregation explicitly.
- Decompose: collection→pickup, pickup→lab receipt, lab receipt→final result; distinguish transportation and intake waiting rather than calling all collection→receipt time “shipping.”
- Preserve immutable raw events and ingestion timestamps. Handle duplicate events, replays, late data, nulls, impossible time order, and corrections.
- Index by study/site/time and operational join keys. Use appropriate FK constraints and restrict data by authorized study/site.
- Anomalies are derived detection results, not a primary independent data source; store them in operations.detected_anomalies, not a mandatory new database server.
Synthetic dataset strategy
1. Tiny deterministic fixture first: one study, three sites including 104, ~1,000 specimens across September/October 2026; Site 104 experiences a known shipping delay. Fixed random seed and fully linked relational records.
2. Broader synthetic scenarios: shipping disruptions, lab backlog, missing specimens, specimen rejection, incorrect/missing orders, changing SOP or cutoff, conflicting incident evidence, and no-cause/inconclusive cases.
3. Larger performance fixture later: perhaps 10 studies, 50 sites, ~20,000 specimens, hundreds of incidents, with realistic event volumes and distribution shifts. These are synthetic development sizes, not production claims.
4. Evaluation ground truth must be generated/kept separately from any agent-accessible data and document indexes; track scenario labels and expected evidence IDs.
5. Vary missingness, delayed ingestion, noise and confounders to prevent an agent from simply pattern-matching a planted keyword.
6. Specialist tool contracts
The default should be typed, allowlisted domain tools rather than unconstrained model-generated SQL. All SQL execution must be read-only, parameterized, bounded, authorized, and logged.

Suggested contracts (illustrative):
compare_turnaround(study_id: str, site_id: str, baseline_start: str, baseline_end: str,
                   current_start: str, current_end: str) -> TurnaroundComparison
breakdown_turnaround(study_id: str, site_id: str, start: str, end: str) -> StageDurations
shipment_exception_summary(study_id: str, site_id: str, start: str, end: str) -> ExceptionSummary
search_incident_records(study_id: str, site_id: str, start: str, end: str) -> list[IncidentEvidence]
search_documents(query: str, study_id: str, site_id: str | None, top_k: int) -> list[DocumentEvidence]
detect_metric_shift(series_id: str, baseline_window: str, current_window: str) -> AnomalyResult
Outputs should contain source_ids, query/data snapshot, units, cohort sizes, methodology, timestamps, and error/insufficient-data information. Tool failures must be distinct from valid zero-result responses.
7. Hybrid document retrieval
Document storage: versioned source PDFs/reports in an object store, with metadata such as document ID, revision, study, site, source type, effective dates and ACL.

Ingestion pipeline: parse PDF/text → segment by section and semantic boundaries → preserve page/source offsets → create chunks → compute dense embeddings → index chunks in Qdrant → index lexical representations for BM25 → track ingestion and index versions.

Query pipeline: enforce study/site ACL filters before retrieval → perform BM25 and vector retrieval → combine ranked candidates via RRF → cross-encoder rerank → return passages with document IDs/pages/revisions and exact supporting text. Allow an explicit “no relevant evidence” result. Retrieval scores are relevance proxies, not proof of causation.

Important: This RAG specialist is distinct from the user's separate Agentic RAG Quality Control project. Here, RAG is one specialist inside an operations investigation workflow.
8. Agent orchestration and state
Framework: Python + LangGraph StateGraph, a configurable LLM API/client, Pydantic output schemas. Keep prompts, tool definitions, and model configuration version-controlled. Reuse common tools across agents, with least-privilege grants.

State fields to design:
investigation_id, requester_scope, question, study_id, site_id, requested_window,
plan, pending_tasks, completed_tasks, agent_outputs, evidence_registry,
hypotheses, verification_results, missing_evidence, replan_count,
tool_call_count, time_budget, cost_budget, status, final_report
Suggested workflow: request validation → supervisor plan → fan out selected specialists → join → aggregate evidence → hypothesize → parallel deterministic and semantic verification → decision: (sufficient → report) / (not sufficient, budget remains → replan) / (budget exhausted → inconclusive) → final validation → persisted result.

Concurrency: Fan out only when tasks are independent; bound tool/LLM concurrency to protect databases and provider rate limits. Implement proper graph fan-in/merge semantics rather than racing shared state writes.

State versus memory: Checkpoints persist the current investigation and allow resumption. Document indexes/knowledge stores hold searchable external evidence. They are not interchangeable. Cross-investigation learned knowledge requires explicit governance to avoid leaking information between studies.

Replanning safety: Maximum 3 iterations initially (configurable), explicit tool/time/token/cost budgets, retry only on retriable failures, deduplicate repeated tool calls, and stop with unresolved claims if no new evidence is available.
9. Evidence verification and RCA reporting
Evidence structure: Each factual claim has claim_id, claim_type (numeric/documentary/inference), supporting_evidence_ids, contradicting_evidence_ids, time/site/study scope, verification verdict, and unresolved questions. Keep original source references intact.

Layer 1 — deterministic verification: recompute arithmetic and time-window comparisons; enforce scope/permissions; inspect source existence/version; validate units, temporal ordering and cohort counts; reject nonexistent citations and numerical claims inconsistent with source data.

Layer 2 — semantic verification: LLM compares each textual claim with cited excerpts, classifying supported, contradicted, insufficient with reasons and exact evidence spans. LLM verifier judgments are not mathematically guaranteed; calibrate/test on labeled entailment cases and escalate consequential or ambiguous findings.

Decision: If supported evidence is adequate to answer the user, generate a cautious report. If not, replan or return an inconclusive report explaining what is missing. Never promote a hypothesis into a proven cause merely because an incident log mentions a related event.

Report contract (proposal):
{
  "investigation_id": "INV-104-202610",
  "status": "supported_hypothesis",
  "question": "Why did lab turnaround increase at Site 104?",
  "summary": "Transit delays were the leading contributor in the synthetic example.",
  "metrics": [{"name": "average_tat_hours", "baseline": 48, "current": 72, "unit": "hours"}],
  "findings": [{"claim": "Transit increased", "verdict": "supported", "evidence_ids": ["METRIC-02"]}],
  "hypotheses": [{"description": "Courier pickup disruption", "status": "likely", "evidence_ids": ["INC-104"]}],
  "uncertainties": ["Incident timing alone does not establish sole causality"],
  "recommendations": ["Have an operations manager review courier pickup records"]
}
Output is synthetic and illustrative; do not use fabricated confidence probabilities. Human approval is required before operational changes with meaningful business or clinical implications.
10. Production deployment architecture
Target: Azure-oriented deployment, not required for the initial prototype.
- FastAPI gateway authenticates, validates, rate-limits, creates idempotent investigation requests, returns 202 Accepted plus investigation_id; clients poll GET /investigations/{id} or receive approved notifications.
- Durable queue/broker decouples requests from multi-minute investigations. Acknowledgment/retry/dead-letter behavior must be implemented explicitly; queues can deliver a job more than once.
- LangGraph background workers consume queue jobs. Workers reload durable checkpoints, call scoped data tools, and persist progress and final reports.
- AKS/Kubernetes orchestrates FastAPI and worker pods, health checks, rolling deployments, resource isolation, and restarts. KEDA may autoscale workers from queue depth; cluster node autoscaling is a separate configuration. Kubernetes itself does not create durable workflows or ensure exactly-once execution.
- Prefer managed PostgreSQL, object storage, LLM endpoint, and (where reasonable) hosted Qdrant outside the initial cluster. Do not run every service inside Kubernetes without cause.
- Use credential management (Azure Key Vault or equivalent), workload identities, TLS, private networking where appropriate, encryption, and strict role separation.
- Checkpoint state is durable; operations must be replay-safe/idempotent. Include timeouts, cancellation, exponential backoff, circuit breakers, safe failure states, and budgets.
- Capture structured traces and metrics via LangSmith and/or OpenTelemetry with appropriate sensitive-data redaction.
Why Kubernetes: Not “millions of users”; it is useful for orchestrating, scaling, upgrading, and recovering containerized API/worker workloads once their operational requirements justify the cost. Start with a local Python process, then deploy to a simpler managed container platform or AKS based on measured need.
11. Security, privacy, and clinical safeguards
- Development must use synthetic/no-PHI data. If ever using real records, obtain organizational approval and applicable regulatory/privacy/security review first.
- Apply RBAC/ABAC at study/site scope; pass authorization through every tool and retrieval filter, not only the API gateway.
- Use read-only database roles, parameterized allowlisted queries, query timeouts/limits, isolated service accounts, and no arbitrary write actions from LLMs.
- Treat retrieved documents as untrusted data; protect against prompt injection and instructions embedded in SOPs or incident files.
- Record immutable audit events, model/prompt/index versions, source provenance, access decisions, and incident data revisions.
- Redact/minimize sensitive fields in prompts, traces, error logs, checkpoints and evaluation exports.
- Maintain a human approval gate for consequential recommendations and any future write-back functionality.
12. Evaluation plan — measurable rather than resume-driven
Primary measures:
Metric	Definition / guidance
End-to-end investigation success	Correct, sufficiently supported outcome including expected evidence and appropriate abstentions divided by total labeled scenarios
Evidence support / precision	Fraction of evaluated factual claims actually supported by cited evidence; report unsupported causal claims separately
Tool correctness and success	Valid authorized tool invocations, correct input bindings, and successful execution
RCA latency p50 / p95	Request accepted → final report, segmented by queue, model, SQL, retrieval, verification
Cost per investigation	Actual token usage + model API charges + compute/storage allocation
Replanning effectiveness	Fraction of previously blocked cases resolved correctly after additional evidence, with loop budgets
Analyst time saved	Compare human investigation time on matched tasks against a controlled/manual baseline
Reliability	Queue retry rate, replay correctness, crash recovery, timeout, inconclusive/abstention behavior


Targets discussed: ~90% end-to-end investigation success and ~3× faster RCA. They are unverified targets, not implementation results. Build an independent held-out scenario set, document baseline and scoring rubric, perform error analysis, then publish actual results (even if lower).

Test scenarios: valid known causes, multiple plausible causes, unknown cause, missing time intervals, conflicting sources, misleading incident coincidence, stale PDFs, unauthorized study access, prompt injection in documents, duplicate events, tool timeout, LLM malformed output, checkpoint crash/retry, and extremely long investigations.
13. Recommended implementation milestones for Codex
M0 — Audit the starter (immediate). Read app.py, existing README, requirements, tests, sample outputs. Verify the deterministic CLI and tests. Summarize what's implemented versus target architecture. Do not rewrite working code simply to match the target picture.

M1 — Realistic synthetic relational foundation. Build one study/three sites, realistic specimens, shipments, shipment events, lab orders/results and incidents in a well-defined schema. Start SQLite or local PostgreSQL; prefer PostgreSQL before multi-agent deployment. Add schema migrations, seed reproducibility, FK and timestamp validation, indexed read-only views. Validate Site 104 has an intentional October shipping disruption.

M2 — Typed deterministic tools and RCA baseline. Build turnaround breakdown, missing-results checks, incident lookup, anomaly computations, source provenance, structured report. Add integration and negative tests. No LLM necessary yet.

M3 — One LLM planner/single-agent tool loop. Configure LLM provider, typed structured plans, safe tool selection, tool result observation, controlled retries. Compare results to deterministic baseline. Teach planning, ReAct and boundaries.

M4 — Document RAG. Add synthetic versioned PDFs/SOPs/incidents, parse/chunk/index, BM25 + vectors + RRF + rerank, exact citations and tenant filters; test retrieval and injection resistance.

M5 — Four-role LangGraph architecture. Supervisor plus SQL, Document RAG and Anomaly specialists. Selective parallel fanout, controlled shared state, explicit fan-in. Hypothesis generation and limited replanning.

M6 — Hybrid verification. Deterministic claim checks, semantic support checks, explicit contradictory evidence, evidence sufficiency gate, human-review/inconclusive outcomes.

M7 — Production API and durable execution. FastAPI endpoints, durable queue, checkpoint persistence, idempotency, auth/scope, tracing, retries and CI. Make crash/replay behavior testable.

M8 — Cloud deployment and scale tests. Deploy to managed Azure services and optionally AKS/KEDA if justified, with configured scaling, secrets, resource limits, observability and deployment rollback. Measure queue and worker behavior under load.

M9 — Evaluation and interview defense. Run held-out investigations; measure outcomes, latency, cost, evidence quality and analyst effort. Produce an architecture decision record (ADR) for major trade-offs, an honest metrics report and a live demo.
Definition of done per milestone
- Clear user story and acceptance test.
- Typed implementation, clean module boundaries, tests passing.
- At least one failure/edge case tested.
- Security and provenance considered.
- README / decision log updated with implemented behavior.
- Measured results only; no inflated performance claims.
- Student can explain what was built, why this design, trade-offs, how validated, and failure modes.
14. Suggested future repository layout (not current structure)
clinical-ops-intelligence/
  README.md
  pyproject.toml
  .env.example                 # names only; no real secrets
  migrations/
  data/
    synthetic/                # seed generator + fixtures
    eval_ground_truth/        # NOT indexed or exposed to agents
  src/clinical_ops/
    api/                      # FastAPI request/status/report
    config/                   # settings, feature flags
    db/                       # models, repos, SQL tools
    ingestion/                # events, document parsing
    retrieval/                # BM25, vectors, RRF, rerank
    analytics/                # TAT, anomaly calculations
    agents/                   # supervisor + three specialists
    orchestration/            # LangGraph states, graphs, checkpoints
    evidence/                 # registry + provenance + aggregation
    verification/             # numeric + semantic validators
    reporting/                # RCA schemas + generation
    eval/                     # scenarios, scoring, benchmarks
    observability/            # traces, metrics, audit
    workers/                  # async queue consumers
  tests/
    unit/
    integration/
    end_to_end/
    security/
  deploy/                     # Future deployment configuration
  docs/                       # ADRs + study notes
Do not create every empty folder in advance. Add modules when actual functionality warrants them.
## 15. Working with the existing data

- **PostgreSQL.** Set `DATABASE_URL` to connect to the existing Neon development database when querying structured trial operations records.
- **Documents.** Use `data/documents/` for extraction and indexing. Its manifest lists the 1,075 files across 25 studies with study IDs, revisions, effective dates and checksums.
- **Visual practice.** In the document manifest, `visual_exhibit` identifies the six PDFs with extended examples and gives their one-based page ranges. The annotated kit image in the Study B lab manual contains instructions inside the image itself.
- **Evaluation.** `data/eval_ground_truth/` holds golden questions, expected answers, document locations, reference SQL and validation reports. Keep these files outside any ingestion path.
- **Fixture rebuilds.** On the machine that prepared the fixtures, `.local/fixture-build/` holds the setup tools and the original instructions in `SETUP.md`. To use those instructions, restore its contents to their original project-relative paths.

## 16. Document extraction

Install the extraction dependencies in a virtual environment. Docling needs its
layout and TableFormer model weights in the local cache or network access to
download them on the first PDF run. PDF OCR is disabled.

```text
python -m pip install -r requirements-extraction.txt
python -m extraction --id OPS-A-LPR-20261122-v01 --id OPS-A-INC-20261122-v01 --id OPS-A-SPR-20261122-v01
python -m unittest discover -s tests -v
```

Set `GEMINI_API_KEY` in `.env` to describe figures, diagrams and charts.
All PDF pages in the corpus have selectable text. The default model is `gemini-3.5-flash-lite`.
Use `--vlm-model` to select another Gemini model. For a different
OpenAI-compatible provider, set `--vlm-url`, `--vlm-model` and, if required,
`EXTRACTION_VLM_API_KEY`. The configured endpoint receives each rendered crop.

```text
python -m extraction
```

Use `--native-only` to record PDF visual locations without sending crops.
A later Gemini run processes the saved locations and reuses native extraction.
The command checkpoints outputs per document and skips completed files with
matching source checksums. Outputs go
to `data/extracted/<study_id>/<document_id>.json`, with a summary in
`data/extracted/report.json`. Pass `--format` to restrict a batch or
`--overwrite` to rebuild matching files. The command exits with code 2 if
any selected document is partial or failed.

Elements carry source coordinates, ordered positions, and their current
section. PDF boxes use top-left coordinates in points, Word locations use
source block numbers and explicit page breaks, and Excel locations use
worksheet names and cell addresses. Table cells keep spans, header flags and
values. Excel formulas also keep their saved results. A table or visual can
refer to its neighboring elements by their order numbers. Vision
transcriptions are marked unverified. For native PDF figures, selectable labels
inside the crop are saved separately from the model transcription.
