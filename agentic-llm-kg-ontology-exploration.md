# You:

Methods that agentically (for example through LLMs with tool use) perform query answering on big knowledge graphs and/or big ontologies (i.e. Wikidata) and/or simultaneously collect an underlying knowledge graph

# Emergent Mind:

# Agentic QA over large KGs/ontologies (e.g., Wikidata) and simultaneous KG acquisition

Agentic KGQA has converged on a few recurring system patterns: (i) **LLM-as-controller** that plans multi-step interaction with a KG backend (SPARQL/Cypher/API), (ii) **tool-augmented execution** where the LLM emits constrained actions (query fragments, API calls, graph operators) and receives execution feedback, and (iii) **graph growth during inference** via triple generation/completion or via building a task-local graph index (GraphRAG-style) that is then traversed. Below are the most relevant methods that explicitly target large KGs/ontologies (Wikidata-class scale) and/or construct/expand a KG while answering.

## Agentic querying of big KGs/ontologies (Wikidata/Freebase-scale)

**SPARQL “information navigation” agents (schema exploration + execution feedback).**  
SPINACH is the clearest instance of an in-context **Wikidata SPARQL-writing agent** that behaves like a human expert: it performs iterative schema exploration (property/entity lookup), drafts SPARQL, executes partial queries, inspects failures/empty results, and refines the query in a loop until it stabilizes [2407.11417]. This is “agentic” specifically because the policy is *interaction-driven*: the LLM conditions on a running state of actions/observations and uses endpoint feedback as supervision signal at inference time, rather than emitting a single SPARQL in one shot.

**Toolbox-driven KG reasoning agents (function-call programs over KG executors).**  
KG-Agent turns KGQA into an **autonomous program synthesis/execution loop**: the LLM emits function calls (e.g., relation expansion, disambiguation, set operations like `intersect`/`count`), a KG executor runs them, and a memory buffer stores the evolving reasoning program and retrieved KG snippets [2402.11163]. It is trained by converting existing gold logical forms (e.g., SPARQL-derived reasoning traces) into code-like instruction trajectories, enabling smaller LLMs to reliably operate the tool API instead of hallucinating.

**Decomposition + grounding agents for large schemas.**  
DARA explicitly splits the process into **iterative task decomposition** (high-level) and **schema grounding** (low-level), using KG tools like relation/neighbor lookup to select plausible predicates before composing the executable form [2406.07080]. The point is to control search in large and incomplete schemas by repeatedly narrowing the candidate predicate space, which is the main bottleneck in Wikidata/enterprise ontologies.

**Universal/KB-agnostic “just-in-time linking” for arbitrary SPARQL endpoints.**  
If you care about *deploying across many large KGs/ontologies without per-KG preprocessing*, KGQAn maps questions into an intermediate abstract form and then performs **just-in-time linking** to a target KG using only the RDF store’s public indices/APIs at query time [2303.00595]. This is less “agentic” than SPINACH/KG-Agent, but it is operationally important for big heterogeneous ontologies where building bespoke linkers is expensive.

## QA while expanding or constructing an underlying KG

**QA over incomplete KGs via triple generation during traversal.**  
Generate-on-Graph (GoG) addresses *incompleteness* by interleaving **graph search** with **LLM triple generation**: the LLM alternates Thinking → Searching (expand along chosen relations) → Generating (add missing triples when the KG lacks required facts) [2404.14741]. This is the most direct example of “simultaneously collect an underlying KG” during QA—though the generated facts require downstream verification because the method is susceptible to plausible-but-wrong completions.

**GraphRAG pipelines that build a task-local KG index from text, then traverse it.**  
KG-RAG constructs a KG from unstructured documents and then answers questions by traversing it with an LLM-guided “Chain of Explorations” procedure [2405.12035]. More broadly, GraphRAG work formalizes “build graph → graph-guided retrieval → generation” as a general pattern, often yielding better multi-hop attribution than chunk-only RAG [2408.08921]. If your “KG acquisition” is from documents rather than from the Web/KG completion, this line is usually the most practical.

**Extracting new Wikidata facts from the Web using QA signals.**  
“Wikidata as a seed for Web Extraction” uses Wikidata as supervision to train models that extract **new candidate triples from HTML/text/tables across websites**, proposing them for human validation—effectively a QA-inspired fact acquisition loop to grow Wikidata-scale KGs [2401.07812]. This is relevant if you want an agent that answers questions *and* opportunistically harvests missing facts to improve the base KG.

**Multi-agent KG construction systems (roles + external retrieval + validation loops).**  
AutoKG proposes a multi-agent setup (assistant/domain-expert/web-searcher roles) to iteratively propose, check, and refine triples and small KGs using external sources [2305.13168]. The paper is more conceptual/qualitative than SPINACH/KG-Agent, but it captures an important “agentic KGC” direction: separating proposing vs. verifying behaviors across agents to reduce hallucinated triples.

## Practical design implications (what to pick when)

For **Wikidata-scale SPARQL endpoints**, methods that *execute and repair* queries in a loop are the most robust to schema surprises—SPINACH-style navigation [2407.11417] or decomposition+grounding agents like DARA [2406.07080]. If you control the KG backend and can expose a constrained tool API, KG-Agent’s function-calling programs tend to be easier to stabilize than free-form SPARQL generation [2402.11163].

For **simultaneous KG acquisition**, there are two distinct regimes. If the KG is missing facts but the domain is within the LLM’s parametric knowledge, GoG-style generation can fill gaps online [2404.14741] (but needs verification). If the KG must be built from corpora or the Web, GraphRAG/KG-RAG style “build local graph then traverse” [2405.12035] or Wikidata-seeded extraction [2401.07812] is usually safer because it grounds new triples in retrieved evidence.

## Conclusion

The most “agentic” large-KG/ontology QA systems are those that treat SPARQL/Cypher execution (and schema lookup) as an interactive environment, using endpoint feedback to iteratively refine queries—exemplified by SPINACH [2407.11417] and DARA [2406.07080]. For simultaneously growing a KG during QA, Generate-on-Graph provides an explicit search-and-generate loop over incomplete KGs [2404.14741], while GraphRAG-style pipelines and Wikidata-seeded web extraction emphasize evidence-backed acquisition [2405.12035, 2401.07812].