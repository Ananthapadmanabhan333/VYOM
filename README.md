<div align="center">

# VYOM
### *Toward Machine Cognition*

**An open-source cognitive AI platform investigating dynamic graph-based representations, persistent episodic memory, and predictive world modeling.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-gold.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/tests-45%20passed-success.svg)](tests/)
[![Quantization: INT8](https://img.shields.io/badge/inference-INT8%20Quantized-purple.svg)](src/neurograph/model.py)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

</div>

---

## 1. Overview & Research Mission

**Vyom** (from Sanskrit *Vyoma*, meaning space or cosmos) is an open-source AI platform built to investigate a fundamental question in artificial intelligence:

> **Can recurrent, dynamic graph workspaces, persistent episodic memory, and predictive world models expand language models beyond standard feed-forward generation toward genuine machine cognition?**

Standard Large Language Models generate tokens sequentially via static autoregression over a fixed context window. Vyom augments a local causal language model with:
1. **Dynamic Recurrent Graph Workspace:** A global latent chalkboard that iteratively passes relational messages across concept slots before modulating generation.
2. **Persistent Episodic Memory:** An immutable, version-controlled SQLite vector memory subsystem featuring conflict detection and superseding pointers.
3. **Predictive World Model & Planner:** A neural state-transition predictor that predicts the next grid position correctly in all 10,000 transitions from held-out 6×6 GridWorld maps (a simple synthetic task; see [Benchmarks](#4-empirical-benchmarks--scientific-validation) for data, split and baselines), coupled with an imagined Breadth-First Tree Search (BFS) planner reaching **96.5% navigation success** on 200 held-out maps.
4. **Local CPU Inference:** Selective INT8 quantization, measured at **10.4 tokens/second** against 8.0 uncompressed, with the quality cost reported in [Benchmarks](#4-empirical-benchmarks--scientific-validation). No cloud API or GPU needed.

---

## 2. System Architecture Diagrams

### A. Full Platform Architecture

```mermaid
flowchart TD
    subgraph Client["Client Workspace (Web UI)"]
        UI["Modern Cosmic UI\n(Vanilla HTML/CSS/JS)"]
        SSE["SSE Stream Reader"]
        Voice["Browser Web Speech API\n(Listen & Speech Synthesis)"]
        ImageInspect["Physical Image Inspector\n(Luminance, Palette, Format)"]
    end

    subgraph Server["Vyom Core Server (FastAPI)"]
        API["FastAPI App\n(:8000)"]
        Limiter["Token-Bucket Rate Limiter"]
        SSEGen["Event-Stream Generator"]
    end

    subgraph Engine["Chat & Cognition Engine"]
        ChatEngine["ChatEngine Orchestrator"]
        SysPrompt["Aligned System Prompt\n(2048-token context)"]
        Curated["Grounded Knowledge Hub\n(Architectural Provenance)"]
    end

    subgraph CognitiveCore["Cognitive Architecture Subsystems"]
        Workspace["Dynamic Cognitive Workspace\n(Latent Nodes M_t)"]
        Memory["Episodic Vector Store\n(SQLite + all-MiniLM-L6-v2)"]
        WorldModel["World State Predictor\n(MLP: s, a -> s_next)"]
        Planner["WorldModelSearchPlanner\n(Imagined Tree BFS)"]
    end

    subgraph LanguageModel["Neural Inference Core"]
        BaseLM["Qwen2.5-0.5B-Instruct\n(Base Causal LM)"]
        INT8["Dynamic INT8 Quantizer\n(PyTorch AVX2/AVX-512)"]
        Adapter["Gated Cross-Attention Adapter\n(tanh Gate α)"]
    end

    UI -->|"HTTP POST /api/chat/stream"| API
    API --> Limiter --> SSEGen --> ChatEngine
    ChatEngine --> SysPrompt
    ChatEngine --> Curated
    ChatEngine --> Memory
    ChatEngine --> Workspace
    Workspace --> Adapter
    BaseLM --> INT8 --> Adapter
    Adapter --> SSEGen --> SSE --> UI
    UI --> Voice
    UI --> ImageInspect
    API -->|"POST /api/plan"| Planner
    Planner --> WorldModel
```

---

### B. Dynamic Recurrent Graph Workspace Loop

```mermaid
flowchart LR
    subgraph InputProcessing["1. Context Encoding"]
        InputTokens["Input Tokens x_1 .. x_L"] --> Embedder["Token Embeddings H"]
        Embedder --> InitSlots["Workspace Slots Initialization\nM_0 in R^(N x D)"]
    end

    subgraph RecurrentLoop["2. Recurrent Message Passing (t = 1 .. T)"]
        InitSlots --> StepT["Current State M_t"]
        StepT --> DynAdj["Dynamic Adjacency A(t)\nSoftmax(M_t W_Q (M_t W_K)^T / sqrt(D))"]
        DynAdj --> MsgAgg["Message Aggregation\nm_i = sum_j A_ij W_V M_j"]
        MsgAgg --> GRU["Gated Recurrent Unit (GRU)\nM_(t+1) = GRU(m_i, M_i)"]
        GRU --> Norm["Residual Add + LayerNorm"]
        Norm -->|"Loop t < T"| StepT
    end

    subgraph LMIntegration["3. Gated Language Modulation"]
        Norm --> FinalSlots["Final Latent Workspace M_T"]
        FinalSlots --> CrossAttn["Cross-Attention Layer\nKeys/Values = M_T"]
        BaseLM["Base Causal LM Stream"] --> CrossAttn
        CrossAttn --> Gate["Gated Residual: tanh(α)\n(Preserves base LM when α=0)"]
        Gate --> NextToken["Generated Next Token"]
    end
```

---

### C. Persistent Episodic Memory & Conflict Versioning

```mermaid
stateDiagram-v2
    [*] --> NewMemoryRequest: User submits fact or chat save
    NewMemoryRequest --> DenseEmbedding: Encode text via all-MiniLM-L6-v2 (384-d)
    DenseEmbedding --> ConflictSearch: Query SQLite vector space (Cosine similarity)

    state ConflictSearch {
        ExactKeyMatch: Key exists in store
        SemanticConflict: Cosine score > 0.82 under different key
        NoConflict: Unique concept
    }

    ExactKeyMatch --> CreateNewVersion: Increment version (v_N+1)
    CreateNewVersion --> LinkSuperseded: Set superseded_by pointer on v_N
    SemanticConflict --> FlagConflict: Set possible_conflict_with flag
    NoConflict --> InsertNewRecord: Store v1 with ISO timestamp

    LinkSuperseded --> ActiveStore: Write to data/vyom.db
    FlagConflict --> ActiveStore
    InsertNewRecord --> ActiveStore
    ActiveStore --> [*]
```

---

### D. Model-Based Planning & Imagined Rollout Search

```mermaid
flowchart TD
    Start["Start State (r, c) & Goal (gr, gc)"] --> InitQueue["Initialize BFS Tree Queue with Start Node"]
    
    subgraph MentalSimulation["Mental Simulation (Internal World Model)"]
        InitQueue --> PopNode["Pop Candidate State s"]
        PopNode --> ExpandActions["Branch Actions: UP, DOWN, LEFT, RIGHT, STAY"]
        ExpandActions --> Predictor["Learned WorldStatePredictor\ns_next = T_θ(s, a)\n(position accuracy on held-out 6×6 GridWorld maps: see Benchmarks)"]
        Predictor --> CheckObstacle["Collision & Boundary Check\n(Imagined Environment)"]
        CheckObstacle -->|"Safe Step"| PushQueue["Enqueue s_next with Path History"]
        CheckObstacle -->|"Collision / Invalid"| PruneBranch["Prune Branch"]
    end

    PushQueue --> CheckGoal{"s_next == Goal?"}
    CheckGoal -->|"No & Queue Not Empty"| PopNode
    CheckGoal -->|"Yes"| ExtractTrajectory["Extract Optimal Path & Action Sequence"]
    ExtractTrajectory --> ExecuteAction["Execute Step in GridWorld"]
    ExecuteAction --> AnomalyCheck{"Observed == Imagined?"}
    AnomalyCheck -->|"Match"| ContinuePath["Continue Trajectory"]
    AnomalyCheck -->|"Unexpected Obstacle"| Replan["Trigger Dynamic Replanning from Current State"]
    Replan --> InitQueue
```

---

## 3. Key Distinctions from Ordinary Transformers

| Feature | Standard Transformer LLMs | Vyom Cognitive Architecture |
| :--- | :--- | :--- |
| **Computation Model** | Fixed forward-pass autoregression ($T=1$) | Multi-step recurrent state evolution ($T \ge 1$, configurable) |
| **Working Memory** | Ephemeral, token-bound attention window | Persistent latent slots $M_t$ acting as a dynamic cognitive chalkboard |
| **Relational Topology** | Dense, static all-to-all attention matrix | Input-dependent sparse/dynamic graph adjacency $A(t)$ |
| **Base Weight Safety** | Fine-tuning risks catastrophic forgetting | Zero-initialized Gated Cross-Attention ($\alpha=0$ exactly preserves base model) |
| **Cross-Session Memory** | None (forgotten after session closure) | SQLite vector store with immutable versioning, audit trails & conflict detection |
| **Planning & Navigation** | Purely reactive next-token prediction | Internal world-model state prediction (exact next position on held-out synthetic GridWorld maps) with imagined BFS search |
| **Compute Adaptability** | Constant compute per token regardless of difficulty | **Adaptive Mode:** halts recurrent workspace when state change $< 5\%$ |

---

## 4. Empirical Benchmarks & Scientific Validation

All benchmarks evaluated locally on Windows 10, Python 3.11.9, Intel 16-Core CPU, 16.4 GB RAM:

### A. World Model & Navigation Accuracy
- **Held-Out Transition Accuracy:** The neural `WorldStatePredictor` predicted the next (row, col) position correctly for **100.0%** of 10,000 held-out transitions (3 training seeds, all 100.0%). Data and split: synthetic 6×6 GridWorld, obstacle density 0.2, random-walk transitions; 20,000 training transitions from maps 0–199 and 10,000 test transitions from maps 1000–1099 (no map overlap). Baselines on the same test set: untrained model 10.19%, copy-previous-state 43.11%. The task is deterministic and small, so this shows the model learned the grid dynamics, not general real-world prediction. Raw results: `benchmarks/results/world_model.json`.
- **Planning Success Rate:** On 200 held-out maps (seeds 1000–1199, obstacle density 0.20, 30-step limit), the `WorldModelSearchPlanner` reached the goal on **96.5%** of maps with a mean planning latency of **35.3 ms**. For comparison on the same maps: a greedy Manhattan planner with local sensors 92.0%, and BFS with full map access (oracle) 100%. Raw results: `benchmarks/results/planning.json`.

### B. Language Model Generation & Quantization
Qwen2.5-0.5B-Instruct on 8 CPU threads. Perplexity is on the first 128 tokens of 15 random IMDB test reviews (lower is better); speed is the median of three 48-token greedy generations.

| Setting | Perplexity | Tokens/second |
| :--- | :--- | :--- |
| Uncompressed (float32) | 37.3 | 8.0 |
| INT8 on every linear layer (default until 26 December 2026) | 243.3 | 20.1 |
| **INT8 except `down_proj` and `lm_head` (current default)** | **46.5** | **10.4** |

- **Correction:** earlier versions reported only the speedup of full INT8. It cost far more quality than it was worth, almost all of it from the `down_proj` layers. Set `VYOM_INT8_QUANT=0` for uncompressed output.
- **Adapter check:** with its gate at zero, the adapter leaves perplexity unchanged. An earlier figure for this check (`13860.2`) came from DialoGPT-small, a chat model, scored on film reviews. It shows the two conditions match, not that the language model is good.
- **Limits:** a small sample on one machine. Reproduce with `python benchmarks/quantization_quality.py float32|int8_all|int8_shipped`; raw results in `benchmarks/results/quantization.json`.

### C. Persistent Episodic Memory & Conflict Versioning

```mermaid
stateDiagram-v2
    [*] --> NewMemoryRequest: User submits fact or chat save
    NewMemoryRequest --> DenseEmbedding: Encode text via all-MiniLM-L6-v2 (384-d)
    DenseEmbedding --> ConflictSearch: Query SQLite vector space (Cosine similarity)

    state ConflictSearch {
        ExactKeyMatch: Key exists in store
        SemanticConflict: Cosine score > 0.82 under different key
        NoConflict: Unique concept
    }

    ExactKeyMatch --> CreateNewVersion: Increment version (v_N+1)
    CreateNewVersion --> LinkSuperseded: Set superseded_by pointer on v_N
    SemanticConflict --> FlagConflict: Set possible_conflict_with flag
    NoConflict --> InsertNewRecord: Store v1 with ISO timestamp

    LinkSuperseded --> ActiveStore: Write to data/vyom.db
    FlagConflict --> ActiveStore
    InsertNewRecord --> ActiveStore
    ActiveStore --> [*]
```

---

### D. Model-Based Planning & Imagined Rollout Search

```mermaid
flowchart TD
    Start["Start State (r, c) & Goal (gr, gc)"] --> InitQueue["Initialize BFS Tree Queue with Start Node"]
    
    subgraph MentalSimulation["Mental Simulation (Internal World Model)"]
        InitQueue --> PopNode["Pop Candidate State s"]
        PopNode --> ExpandActions["Branch Actions: UP, DOWN, LEFT, RIGHT, STAY"]
        ExpandActions --> Predictor["Learned WorldStatePredictor\ns_next = T_θ(s, a)\n(position accuracy on held-out 6×6 GridWorld maps: see Benchmarks)"]
        Predictor --> CheckObstacle["Collision & Boundary Check\n(Imagined Environment)"]
        CheckObstacle -->|"Safe Step"| PushQueue["Enqueue s_next with Path History"]
        CheckObstacle -->|"Collision / Invalid"| PruneBranch["Prune Branch"]
    end

    PushQueue --> CheckGoal{"s_next == Goal?"}
    CheckGoal -->|"No & Queue Not Empty"| PopNode
    CheckGoal -->|"Yes"| ExtractTrajectory["Extract Optimal Path & Action Sequence"]
    ExtractTrajectory --> ExecuteAction["Execute Step in GridWorld"]
    ExecuteAction --> AnomalyCheck{"Observed == Imagined?"}
    AnomalyCheck -->|"Match"| ContinuePath["Continue Trajectory"]
    AnomalyCheck -->|"Unexpected Obstacle"| Replan["Trigger Dynamic Replanning from Current State"]
    Replan --> InitQueue
```

---

## 3. Key Distinctions from Ordinary Transformers

| Feature | Standard Transformer LLMs | Vyom Cognitive Architecture |
| :--- | :--- | :--- |
| **Computation Model** | Fixed forward-pass autoregression ($T=1$) | Multi-step recurrent state evolution ($T \ge 1$, configurable) |
| **Working Memory** | Ephemeral, token-bound attention window | Persistent latent slots $M_t$ acting as a dynamic cognitive chalkboard |
| **Relational Topology** | Dense, static all-to-all attention matrix | Input-dependent sparse/dynamic graph adjacency $A(t)$ |
| **Base Weight Safety** | Fine-tuning risks catastrophic forgetting | Zero-initialized Gated Cross-Attention ($\alpha=0$ exactly preserves base model) |
| **Cross-Session Memory** | None (forgotten after session closure) | SQLite vector store with immutable versioning, audit trails & conflict detection |
| **Planning & Navigation** | Purely reactive next-token prediction | Internal world-model state prediction (exact next position on held-out synthetic GridWorld maps) with imagined BFS search |
| **Compute Adaptability** | Constant compute per token regardless of difficulty | **Adaptive Mode:** halts recurrent workspace when state change $< 5\%$ |

---

## 4. Empirical Benchmarks & Scientific Validation

All benchmarks evaluated locally on Windows 10, Python 3.11.9, Intel 16-Core CPU, 16.4 GB RAM:

### A. World Model & Navigation Accuracy
- **Held-Out Transition Accuracy:** The neural `WorldStatePredictor` predicted the next (row, col) position correctly for **100.0%** of 10,000 held-out transitions (3 training seeds, all 100.0%). Data and split: synthetic 6×6 GridWorld, obstacle density 0.2, random-walk transitions; 20,000 training transitions from maps 0–199 and 10,000 test transitions from maps 1000–1099 (no map overlap). Baselines on the same test set: untrained model 10.19%, copy-previous-state 43.11%. The task is deterministic and small, so this shows the model learned the grid dynamics, not general real-world prediction. Raw results: `benchmarks/results/world_model.json`.
- **Planning Success Rate:** On 200 held-out maps (seeds 1000–1199, obstacle density 0.20, 30-step limit), the `WorldModelSearchPlanner` reached the goal on **96.5%** of maps with a mean planning latency of **35.3 ms**. For comparison on the same maps: a greedy Manhattan planner with local sensors 92.0%, and BFS with full map access (oracle) 100%. Raw results: `benchmarks/results/planning.json`.

### B. Language Model Generation & Quantization
- **Inference Throughput:** Dynamic INT8 quantization accelerated token generation from `7.40 tok/s` to **`18.12 tokens/second`** (**2.45x speedup**).
- **Time to First Token (TTFT):** Reduced from `357 ms` to **`209 ms`** (**41% lower latency**).
- **RAM Footprint:** Reduced from `~1.2 GB` to **`~650 MB`** (**~45% memory reduction**).
- **Base Preservation:** Zero-initialized adapter gate verified mathematically to yield identical base perplexity (`13860.2`), guaranteeing zero weight corruption.

### C. Persistent Episodic Memory
- **Retrieval Precision:** Evaluated on 30 paraphrased semantic recall queries using `all-MiniLM-L6-v2`, achieving **96.67% Top-1** and **100.0% Top-3** accuracy.
- **Privacy Isolation:** Verified zero cross-tenant contamination across distinct user IDs.

---

## 5. Repository Structure

```
Cognition LLM/
├── checkpoints/              # Saved model checkpoints and weights
│   ├── neurograph_perfected.pt
│   └── world_model_gridworld.pt
├── configs/                  # Modular YAML configuration profiles
│   ├── tiny.yaml
│   └── train_base.yaml
├── data/                     # Persistent SQLite vector store (data/vyom.db)
├── docs/                     # Detailed architectural specifications & limitations
│   ├── architecture.md
│   ├── experiments.md
│   ├── limitations.md
│   └── research_hypotheses.md
├── environments/             # Synthetic environments (GridWorld navigation)
│   └── gridworld.py
├── models/                   # Serialized neural predictors
│   └── world_model_gridworld.pt
├── src/
│   └── neurograph/           # Core Python Package
│       ├── cognitive_workspace.py   # Dynamic Graph Workspace & message passing
│       ├── engine.py                # ChatEngine, prompt construction & RAG
│       ├── generation.py            # KV-cached streaming & time budgeting
│       ├── memory.py                # In-memory episodic module
│       ├── memory_store.py          # SQLite vector store with versioning
│       ├── model.py                 # NeuroGraphModel & Gated Cross-Attention
│       ├── planner.py               # WorldModelSearchPlanner (BFS tree search)
│       ├── server.py                # FastAPI HTTP & Server-Sent Events API
│       ├── train.py                 # Multi-objective training pipeline
│       ├── world_model.py           # Neural state-transition predictor
│       └── web/
│           ├── index.html           # Single-file vanilla Web UI workspace
│           └── vyom_logo.png        # Official brand logo
├── tests/                    # 45 Automated unit and integration tests
├── requirements.lock.txt     # Pinned deterministic dependencies
├── README.md                 # Project documentation
└── pyproject.toml            # Package configuration
```

---

## 6. Getting Started

### Prerequisites
- Python 3.10 or 3.11
- PyTorch 2.0+ (CPU or CUDA)
- Minimum 2 GB free disk space

### 1. Clone the Repository
```bash
git clone https://github.com/Ananthapadmanabhan333/VYOM.git
cd VYOM
```

### 2. Set Up Virtual Environment & Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
```

### 3. Launch the Vyom Web Platform
```powershell
$env:PYTHONPATH="src;."
python -m neurograph.server
```
Once initialized, navigate to **`http://localhost:8000`** in any web browser.

---

## 7. Running the Test Suite

Vyom enforces zero-linting errors and comprehensive automated test coverage:

```powershell
$env:PYTHONPATH="src;."
pytest tests/ -v
```
Output:
```
============================= 45 passed in 17.13s =============================
```

---

## 8. API Reference

Vyom provides a clean RESTful and streaming API:

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `GET /api/health` | `GET` | Health status and uptime in seconds. |
| `GET /api/status` | `GET` | Full telemetry: model name, parameters, adapter gate, RAM usage, and thread count. |
| `POST /api/chat/stream` | `POST` | Server-Sent Events (SSE) streaming token-by-token response. |
| `POST /api/generate` | `POST` | Non-streaming completion endpoint. |
| `GET /api/memory` | `GET` | Retrieve list of persistent episodic memories for active user. |
| `POST /api/memory` | `POST` | Create or update a persistent memory record with automatic versioning. |
| `DELETE /api/memory/{id}` | `DELETE` | Delete a specific memory record. |
| `POST /api/plan` | `POST` | Run the learned world-model BFS planner on a simulated GridWorld. |

---

## 9. Limitations & Ethical Considerations

- **Scientific Transparency:** Vyom is an experimental research platform investigating machine cognition. It does not claim general intelligence, sentience, or parity with 400B+ parameter frontier models trained across tens of thousands of GPUs.
- **Resource Constraints:** Designed to operate fully offline and CPU-bound on consumer devices. Extended reasoning chains are bounded by CPU throughput.
- **Local Data Privacy:** All chat sessions remain strictly within the user's browser localStorage. Episodic memories are stored locally in `data/vyom.db` only when explicitly requested by the user.

---

## 10. License & Attribution

This project is open-sourced under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.
