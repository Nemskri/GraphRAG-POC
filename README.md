# RAG vs Graph RAG: A Practical Comparison

A hands-on POC demonstrating the differences between **Traditional RAG** and **Graph RAG** approaches using Harry Potter data.

## Why This POC?

Traditional RAG and Graph RAG solve the same problem (augmenting LLMs with external knowledge) but work very differently:

| Aspect | Traditional RAG | Graph RAG |
|--------|-----------------|-----------|
| **Retrieval** | Vector similarity search | Entity + relationship traversal |
| **Finds** | Similar text chunks | Connected knowledge |
| **Best for** | "What is X?" questions | "How is X related to Y?" questions |
| **Indexing** | Fast (embeddings only) | Slower (LLM extracts entities) |
| **Cost** | Low | Higher (LLM calls for graph building) |

## The Key Insight

> **Traditional RAG finds similar text. Graph RAG understands connections.**

## How Each Approach Works

### Traditional RAG Flow

```
Query: "What ingredients are in the Ageing Potion?"
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  1. EMBED QUERY                                          │
│     Convert question → 384-dimension vector              │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  2. VECTOR SEARCH                                        │
│     Compare query vector with all chunk vectors          │
│     Return top-5 most similar (cosine similarity)        │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  3. LLM GENERATION                                       │
│     Send: "Context: [5 chunks]. Question: ..."           │
│     LLM generates answer from chunks                     │
└──────────────────────────────────────────────────────────┘
```

### Graph RAG Flow

```
Query: "What ingredients are in the Ageing Potion?"
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  1. EXTRACT ENTITIES (LLM call)                          │
│     "Ageing Potion" → identified as entity               │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  2. MATCH IN KNOWLEDGE GRAPH                             │
│     Find "ageing potion" node in graph                   │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  3. TRAVERSE RELATIONSHIPS                               │
│                                                          │
│     ageing potion ──[contains]──► newt spleens           │
│     ageing potion ──[contains]──► bananas                │
│                                                          │
│     Already found the answer!                            │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  4. GET LINKED CHUNKS                                    │
│     Retrieve text chunks where these entities appear     │
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│  5. LLM GENERATION                                       │
│     Send: relationships + chunks as context              │
│     LLM generates answer with relationship knowledge     │
└──────────────────────────────────────────────────────────┘
```

## Project Structure

```
GraphRAG/
├── data/
│   ├── raw/                  # Source data (PDFs, CSVs, text files)
│   ├── chunks.json           # Processed text chunks
│   ├── vectors.json          # Embeddings for Traditional RAG
│   └── knowledge_graph.json  # Entities & relationships for Graph RAG
├── src/
│   ├── ingest.py             # Parse documents → chunks
│   ├── embeddings.py         # Generate vector embeddings
│   ├── traditional_rag.py    # Vector similarity search + LLM
│   ├── graph_rag.py          # Knowledge graph + traversal + LLM
│   ├── query.py              # Compare both side-by-side
│   ├── run_tests.py          # Run test suite, generate reports
│   └── evaluate.py           # Evaluation metrics
├── test_runs/                # Test results (markdown reports)
├── notebooks/
│   └── comparison.ipynb      # Jupyter notebook for visualization
└── requirements.txt
```

## Quick Start

### 1. Setup

```bash
# Create environment
conda create -n graph-rag python=3.10
conda activate graph-rag

# Install dependencies
pip install -r requirements.txt

# Add your OpenAI API key to .env
echo "LLM_KEY=your-openai-api-key" > .env
```

### 2. Add Data

Place your PDF, text, or CSV files in `data/raw/`

### 3. Build Both RAG Systems

```bash
# Step 1: Parse documents into chunks
python src/ingest.py

# Step 2: Generate embeddings (Traditional RAG)
python src/embeddings.py

# Step 3: Build knowledge graph (Graph RAG)
# --limit reduces chunks for faster/cheaper POC
python src/graph_rag.py --build --limit 100
```

### 4. Query & Compare

```bash
# Compare both systems on a question
python src/query.py "What ingredients are in the Ageing Potion?"

# Interactive mode
python src/query.py -i

# Only Traditional RAG
python src/query.py -t "What is Hogwarts?"

# Only Graph RAG
python src/query.py -g "Which potions contain Valerian?"
```

### 5. Run Test Suite

```bash
# Run predefined tests and generate markdown report
python src/run_tests.py

# Results saved to test_runs/latest.md
```

## Example Output

```
================================================================================
QUESTION: What ingredients does the Babbling Beverage contain?
================================================================================

================================================================================
TRADITIONAL RAG
================================================================================

STEP 1: RETRIEVED CONTEXT (via vector similarity)
----------------------------------------
[Chunk 1] Source: Potions.csv | Similarity: 0.823
> Name: Babbling Beverage
> Known ingredients: Valerian sprigs, Aconite, Dittany
> Effect: Causes uncontrollable babbling...

STEP 2: LLM ANSWER (using above context)
----------------------------------------
The Babbling Beverage contains Valerian sprigs, Aconite, and Dittany.

================================================================================
GRAPH RAG
================================================================================

STEP 1: ENTITIES EXTRACTED FROM QUERY
----------------------------------------
Query entities identified: ['Babbling Beverage']
Matched in knowledge graph: ['babbling beverage']

STEP 2: GRAPH TRAVERSAL (relationships found)
----------------------------------------
  babbling beverage --[contains]--> valerian sprigs
  babbling beverage --[contains]--> aconite
  babbling beverage --[contains]--> dittany

STEP 3: LLM ANSWER (using graph context + chunks)
----------------------------------------
The Babbling Beverage contains three ingredients: Valerian sprigs, 
Aconite, and Dittany.
```

## When to Use Which?

### Use Traditional RAG when:
- Simple "What is X?" questions
- Keyword/semantic search is sufficient
- You need fast indexing
- Cost is a concern

### Use Graph RAG when:
- Questions about relationships: "How is X related to Y?"
- Multi-hop reasoning: "What are the ingredients of potions that use Valerian?"
- Your domain has clear entities and relationships
- Accuracy on relationship queries is critical

## Cost Comparison

For this POC (943 chunks, 100 processed for graph):

| Component | Traditional RAG | Graph RAG |
|-----------|-----------------|-----------|
| Indexing | ~$0 (local embeddings) | ~$0.15 (LLM extraction) |
| Per query | ~$0.001 | ~$0.002 |
| Setup time | ~1 minute | ~3 minutes |

## Tech Stack

- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **LLM**: OpenAI GPT-4o-mini
- **Storage**: Local JSON files (no database needed)
- **Language**: Python 3.10+

## License

MIT

## Contributing

PRs welcome! This is a learning-focused POC.
