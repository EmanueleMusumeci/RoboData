# Experiment Configurations

This directory contains two sets of experiment configurations for testing the RoboData system with different knowledge sources:

## Directory Structure

### `experiment_configs_wikidata/`
Contains experiment configurations that use **Wikidata** as the knowledge source.
- Uses Wikidata API tools (GetEntityInfoTool, SPARQLQueryTool, etc.)
- Experiment IDs are suffixed with `_wikidata`
- Set `knowledge_source: "wikidata"` in each config file

### `experiment_configs_dbpedia/`
Contains experiment configurations that use **DBpedia** as the knowledge source.
- Uses DBpedia API tools (DBpedia GetEntityInfoTool, SPARQLQueryTool, etc.)
- Experiment IDs are suffixed with `_dbpedia`
- Set `knowledge_source: "dbpedia"` in each config file

## Configuration Structure

Each experiment configuration file includes:

```yaml
# Comment describing the experiment (Wikidata) or (DBpedia)
experiment_id: "experiment_name_wikidata"  # or _dbpedia

# Knowledge source selection: "wikidata" or "dbpedia"
knowledge_source: "wikidata"  # or "dbpedia"

orchestrator:
  # ... orchestrator settings
  toolboxes:
    # Toolboxes are automatically configured based on knowledge_source
    local_exploration: []    # Auto-configured
    remote_exploration: []   # Auto-configured based on knowledge_source
    graph_update: []         # Auto-configured
    evaluation: []           # Auto-configured

# ... rest of configuration
```

## Tool Selection

The system automatically selects the appropriate tools based on the `knowledge_source` setting:

- **Wikidata**: Uses tools from `backend/core/orchestrator/multi_stage/toolboxes.py`
- **DBpedia**: Uses tools from `backend/core/toolbox/dbpedia/toolboxes.py`

The tool selection is handled by the `create_configured_toolboxes()` function in `backend/utils.py`.

## Usage Examples

### Running Wikidata Experiments
```bash
python backend/main.py -c experiment_configs_wikidata/QA01_single_hop_hitchhikers_guide.yaml
```

### Running DBpedia Experiments
```bash
python backend/main.py -c experiment_configs_dbpedia/QA01_single_hop_hitchhikers_guide.yaml
```

### Single Query with Knowledge Source Selection
```bash
# Wikidata (default)
python backend/main.py -q "Who wrote The Hitchhiker's Guide to the Galaxy?"

# DBpedia (requires config file with knowledge_source setting)
python backend/main.py -c experiment_configs_dbpedia/QA01_single_hop_hitchhikers_guide.yaml -q "Who wrote The Hitchhiker's Guide to the Galaxy?"
```

## Available Experiments

Both directories contain the same set of experiments, differing only in their knowledge source:

### QA Series (Query Answering)
- `QA01` - Single-hop: The Hitchhiker's Guide to the Galaxy
- `QA02` - Single-hop: Douglas Adams relatives  
- `QA03` - Multi-hop: Tencent founders (QALD-10)
- `QA04` - Single-hop: Douglas Adams relatives and books
- `QA05` - Multi-hop: Veltins brewery (without metacognition)
- `QA06` - Multi-hop: Kubrick novels (without metacognition)
- `QA07` - Kant philosophers (without metacognition)
- `QA07` - Twin cities (without metacognition)
- `QA09` - Tesla ambiguity (without metacognition)
- `QA10` - Open-ended queries

### QB Series (Basic Exploration)
- `QB01` - Subclass neighbors Q42 (without metacognition)
- `QB02` - Ontology root (without metacognition)
- `QB03` - Ontology root and instances (without metacognition)

### QD Series (With Metacognition)
- `QD01` - Single-hop: Douglas Adams relatives and books (with metacognition)
- `QD02` - Multi-hop: Veltins brewery (with metacognition)
- `QD03` - Multi-hop: Kubrick novels (with metacognition)
- `QD04` - Subclass neighbors Q42 (with metacognition)
- `QD05` - Kant philosophers (with metacognition)
- `QD06` - Ontology root and instances (with metacognition)
- `QD07` - Ontology root (with metacognition)
- `QD08` - Twin cities (with metacognition)
