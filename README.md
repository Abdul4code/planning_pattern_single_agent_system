# Planning Pattern Single Agent System

An experimental framework for evaluating different AI agent Plannning Strategies on the HumanEval benchmark using various LLM providers.

## Architectures

The framework supports multiple planning strategies:

- **reflection_refinement**: Iteratively refines code using reflection on execution failures
- **task_decomposition**: Decomposes complex tasks into subtasks
- **multi_plan_selection**: Generates and selects among multiple solution plans
- **memory_augmented**: Leverages persistent memory for improved reasoning
- **external_planner**: Uses external planning services

## Setup

### Requirements

- Python 3.8+
- One or more LLM providers (OpenAI, Groq, Ollama, HuggingFace)

### Installation

1. Clone the repository:
```bash
git clone <repo-url>
cd planning_pattern_single_agent_system
```

2. Setup HumanEval benchmark (required):
```bash
# Clone HumanEval into the project
git clone https://github.com/openai/human-eval.git

# Install HumanEval dependencies
cd human-eval
pip install -e .
cd ..
```

3. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. Install project dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

### API Keys

Set your API keys as environment variables:

**Groq** (Recommended - Free):
```bash
export GROQ_API_KEY="your_key_here"
```

**OpenAI**:
```bash
export OPENAI_API_KEY="your_key_here"
```

**HuggingFace**:
```bash
export HUGGINGFACEHUB_API_TOKEN="your_token_here"
```

**Ollama** (Local):
```bash
# No API key needed - make sure Ollama is running
ollama serve
```

## Usage

### Running Experiments

```bash
python3 run_humaneval.py \
  --architecture reflection_refinement \
  --provider groq \
  --model llama-3.3-70b-versatile \
  --output results.jsonl \
  --limit 10
```

### Command-line Arguments

- `--architecture`: Planning architecture to use (required)
  - Options: `reflection_refinement`, `task_decomposition`, `multi_plan_selection`, `memory_augmented`, `external_planner`
- `--provider`: LLM provider (default: openai)
  - Options: `openai`, `groq`, `ollama`, `huggingface`
- `--model`: Model name (default: gpt-4o-mini)
- `--output`: Output file for samples (default: samples.jsonl)
- `--limit`: Number of tasks to process (default: all)
- `--memory-dir`: Directory for persistent memory storage (optional)

### Available Models

**Groq** (Free, Fast):
- `llama-3.3-70b-versatile` (Recommended)
- `llama-3.1-70b-versatile`
- `llama-3.1-8b-instant`

**OpenAI**:
- `gpt-4` / `gpt-4-turbo`
- `gpt-3.5-turbo`
- `gpt-4o-mini`

**Ollama** (Local):
- `qwen2.5:7b`
- `llama2:7b`
- Any Ollama-supported model

## Example Results

```bash
# Run on 5 tasks with Groq (free)
python3 run_humaneval.py \
  --architecture reflection_refinement \
  --provider groq \
  --model llama-3.3-70b-versatile \
  --output groq_results.jsonl \
  --limit 5
```

Results are saved to `results/` directory with metrics including:
- Number of LLM calls per task
- Token usage
- Execution time
- Test pass/fail status

## Project Structure

```
.
├── run_humaneval.py              # Main experiment script
├── planning_architectures/        # Core strategy implementations
│   ├── base.py                    # Base planning strategy
│   ├── refinement.py              # Reflection & refinement
│   ├── decomposition.py           # Task decomposition
│   ├── multiplan.py               # Multi-plan selection
│   ├── config.py                  # LLM configuration
│   ├── metrics.py                 # Metrics tracking
│   ├── executor.py                # Tool execution
│   ├── tools/                     # Tool implementations
│   │   ├── code_executor.py
│   │   ├── test_runner.py
│   │   └── ...
│   └── driver/                    # Strategy drivers
├── human-eval/                    # HumanEval benchmark
├── chroma_db/                     # Vector database (generated)
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

## Notes

- The `reflection_refinement` architecture performs best when tests fail, triggering multiple refinement iterations
- Groq provides free access to powerful models with fast inference
- Local Ollama setup provides privacy but requires running a local server
- Results are stored in `results/` with CSV metrics and JSONL samples

## License

See LICENSE file for details.
