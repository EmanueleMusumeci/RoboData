# RoboData Experiments Runner

The `run_experiments.sh` script has been updated to support running experiments with different knowledge sources.

## Usage

```bash
./run_experiments.sh [knowledge_source]
```

### Arguments

- `knowledge_source` (optional): The knowledge source to use
  - `wikidata` (default): Use Wikidata experiments
  - `dbpedia`: Use DBpedia experiments

### Examples

```bash
# Run Wikidata experiments (default)
./run_experiments.sh
./run_experiments.sh wikidata

# Run DBpedia experiments  
./run_experiments.sh dbpedia

# Show help
./run_experiments.sh --help
```

## What It Does

1. **Validates the knowledge source** - Ensures the provided argument is either "wikidata" or "dbpedia"

2. **Uses the correct configuration directory**:
   - Wikidata: `experiment_configs_wikidata/`
   - DBpedia: `experiment_configs_dbpedia/`

3. **Saves results to separate directories**:
   - Wikidata: `experiments_wikidata/`
   - DBpedia: `experiments_dbpedia/`

4. **Creates separate log files**:
   - Wikidata: `experiments_wikidata_batch_YYYYMMDD_HHMMSS.log`
   - DBpedia: `experiments_dbpedia_batch_YYYYMMDD_HHMMSS.log`

5. **Runs all experiments** in the selected configuration directory

6. **Generates experiment tables** specific to the knowledge source

## Directory Structure

The script expects the following directory structure:

```
/DATA/RoboData/
├── experiment_configs_wikidata/     # Wikidata experiment configs
├── experiment_configs_dbpedia/      # DBpedia experiment configs
├── experiments_wikidata/            # Wikidata results (created)
├── experiments_dbpedia/             # DBpedia results (created)
└── run_experiments.sh               # This script
```

## Output

Each run generates:

- **Experiment results** in `experiments_[source]/` directory
- **Comprehensive log file** with all experiment outputs
- **CSV tables** with experiment statistics:
  - `experiment_overview.csv` - All experiments overview
  - `batch_QA_table.csv` - Batch A experiments
  - `batch_QB_table.csv` - Batch B experiments  
  - `batch_QC_table.csv` - Batch C consistency test
  - `batch_QD_table.csv` - Batch D experiments with metacognition

## Error Handling

The script will:
- Validate the knowledge source argument
- Check for required directories and files
- Report missing configuration directories with available options
- Exit gracefully with helpful error messages

## Comparing Results

You can easily compare Wikidata vs DBpedia performance by running:

```bash
# Run Wikidata experiments
./run_experiments.sh wikidata

# Run DBpedia experiments  
./run_experiments.sh dbpedia

# Results will be in separate directories for comparison
ls experiments_wikidata/
ls experiments_dbpedia/
```
