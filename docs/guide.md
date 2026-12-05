# DataPilot AI developer guide

DataPilot AI is a university project for conversational analysis of tabular data. Python performs the calculations. A language model chooses tools and explains their results.

## Open the application

From the project directory in PowerShell, run the following command after completing the installation below. Open [DataPilot on this computer](http://127.0.0.1:8501).

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload a CSV or XLSX in the sidebar. Check the preview and column types, then ask a question using a column from your file. For example, a file with a numeric `duration` column supports “Show a histogram of duration.” **Run automatic analysis** starts with the measured profile and lets the selected model request up to two more computations. Expand **Tool trace** to inspect the arguments, results, errors and timings behind an answer.

## Run the local tool-calling check

Use Python 3.11 or newer. From PowerShell in the project directory, run these commands. The explicit interpreter path keeps installation and execution in the same virtual environment.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
.\.venv\Scripts\python.exe -m datapilot.probe
.\.venv\Scripts\python.exe -m pytest -q
```

Start Ollama if its service is stopped. The probe defaults to the installed `gemma4:e4b` tag. Use `--model <installed-local-tag>` to select another local model with tool support.

## How the first tool call works

1. `datapilot/ollama_local.py` checks the installed tags and the model's advertised capabilities. It sends native Ollama messages directly to `127.0.0.1:11434`. The client sets a socket timeout and limits the response size and generated tokens.
2. `datapilot/probe.py` gives Gemma six fixed numbers and the schema of `calculate_mean`. Pydantic creates the schema and validates the actual arguments against the same definition.
3. Python accepts one call to the named function, verifies the input values, and computes their arithmetic mean. It returns the count and mean to Ollama in a tool message.
4. The model reads the result and replies. The command exits successfully only when the reply reports the computed mean. Its JSON output includes the model, arguments, result, final answer, and elapsed time.

The fixture makes the transport check repeatable. A successful call demonstrates that this model can use this tool on this input. The wider evaluation measures how often it selects appropriate tools for unfamiliar questions.

On this Windows machine, Python 3.14.4 and Ollama 0.23.2 ran the installed `gemma4:e4b` model (ID `c6eb396dbd59`). The verified probe called `calculate_mean` on `[4, 8, 15, 16, 23, 42]`, received `{"mean": 18.0, "count": 6}`, and answered `18.0`. It took 410.634 seconds including a cold load. An earlier 240-second cold-load timeout and a compound prompt that produced no native call led to the current timeout and separate instructions for each turn.

## What happens to uploaded data

The first record supplies the column names. UTF-8 CSV supports a configurable one-character separator. Blank fields are missing, literal text such as `NA` stays text, and blank records remain in the table. The loader infers numbers and ISO dates when a whole column supports that interpretation. Leading-zero identifiers stay text. For XLSX, the first worksheet supplies the table. Formula cells retain their expressions as text.

The loader accepts up to 32 MiB, 600,000 data rows, 256 columns and five million cells. These limits apply together. Duplicate counts measure rows identical to an earlier row. The profile includes per-column missing counts, finite numerical summaries, date ranges and categorical cardinality. Numeric statistics report the count of finite observations. Standard deviation uses the sample convention.

## Analytical code map

| Module | Responsibility |
| --- | --- |
| `datapilot/dataset.py` | Read in-memory files and describe their structure and quality |
| `datapilot/analysis.py` | Filter and summarize tables, compute correlations and count IQR outliers |
| `datapilot/charts.py` | Compute bounded chart data and render it locally with Plotly |
| `datapilot/schemas.py` | Publish names, descriptions and argument schemas for the six analytical tools |
| `datapilot/tools.py` | Validate a request and dispatch it to the corresponding Python function |
| `datapilot/providers.py` and `ollama_local.py` | Define the provider contract and speak Ollama's native loopback protocol |
| `datapilot/deepseek.py` | Translate the same tools into consented DeepSeek Chat Completions requests and match each result to its call ID |
| `datapilot/prompts.py` | Present the current question alongside quoted, untrusted schema and context |
| `datapilot/evidence.py` | Choose which values from a local computation can go into the next model request |
| `datapilot/agent.py` | Alternate between model calls and local execution, enforce budgets, and produce a user-visible trace |
| `app.py` | Keep uploads and conversational state in session memory and display tables, figures, and explanations |

Pearson correlation uses complete finite pairs. Spearman applies Pearson to their average ranks. Outlier detection counts values strictly outside the first and third quartiles extended by 1.5 times their difference. Each operation returns structured data and warnings so the caller can explain exclusions and display limits.

## Local and cloud inference

Ollama is the default. The analytical agent allows at most five tool-calling rounds and a final synthesis. Each ordinary round permits up to three calls. A monotonic clock bounds the conversation and each request receives the remaining time. Each pandas computation runs synchronously and a deadline is checked when it returns. The model sees a bounded result summary and the UI keeps the fuller trace. Numerical output checks accept values present in the evidence and ordinary rounding. Interpreting which statistic supports a claim still requires judgment.

The CLI runs the same agent with a local dataset and prints its trace.

```powershell
.\.venv\Scripts\python.exe -m datapilot.ask data/public/day.csv "What is the arithmetic mean of cnt?"
```

In the first real-data check, Gemma selected `column_statistics({"column":"cnt"})` on the 731 daily Bike Sharing records. It reported 4,504.35 rentals per day. An independent sum of 3,292,679 divided by 731 gives 4,504.3488372093025. The agent turn took 27.361 seconds. [UCI Bike Sharing](https://doi.org/10.24432/C5W894)

For DeepSeek, set `DEEPSEEK_API_KEY` in the environment before starting the app. `.env.example` lists the names. The optional `DEEPSEEK_MODEL` setting defaults to `deepseek-flash`. Choose **DeepSeek (cloud)** and grant consent for the current dataset to enable analysis. The app uses the official HTTPS endpoint and requests non-thinking mode. [DeepSeek model names](https://api-docs.deepseek.com/) · [DeepSeek tool calls](https://api-docs.deepseek.com/guides/tool_calls/)

The cloud provider can receive your question, quoted column names and types, and selected aggregate results. Even an aggregate can identify people or reveal sensitive information. Preview rows, grouped table rows, chart coordinates, and uploaded files stay on this computer. The agent shares only the row count for a table smaller than three rows. A cloud follow-up may include previously shared questions and final replies from the same model, dataset and consent period. Changing datasets or providers revokes the grant. The project Streamlit configuration binds to loopback and disables usage telemetry.

## Reproduce the evaluation

Bike Sharing and Student Performance supply the six development questions. The four cross-dataset questions use Online Retail. The downloader pins both archive and extracted table checksums. The CLI uses the full selected tables. [Sources, file selections and preprocessing](../evaluation/SOURCES.md)

1. Run `python -m evaluation.datasets` from the project virtual environment to fetch or verify the files.
2. Open `evaluation/review.json` to inspect the questions, acceptable tools, arguments, independent reference calculations and source digests. To create a fresh review packet, run `python -m evaluation.benchmark prepare --data-dir data/public --out evaluation/new-review.json`.
3. For a development check, use the commands below. Each question starts with an empty history. The same tool catalog, question set, calculations and aggregate evidence policy apply to both providers. Each run writes a new JSON file and checkpoints after each question.
4. For final evaluation, a human reviewer checks each question and reference, fills in `reviewed_by`, and copies its `digest` into `reviewed_digest`. Run the desired split without `--development`. The runner checks the signed-off content against the current cases, data hashes and recomputed references. The held-out split always requires review.

```powershell
python -m evaluation.benchmark run --split dev --provider ollama --development --review evaluation/review.json --output evaluation/results/my-local-run.json
python -m evaluation.benchmark run --split dev --provider deepseek --development --allow-cloud --review evaluation/review.json --output evaluation/results/my-cloud-run.json
python -m evaluation.benchmark summarize --results evaluation/results/my-local-run.json
```

The saved results include model identifiers, settings, package and code versions, tool arguments and results, final answers, statuses, errors and latency. `evaluation/cases.py` defines questions and computes references independently of the analytical tools. `evaluation/scoring.py` checks tool choice, arguments, numerical evidence, chart data, and whether invalid or ambiguous questions receive a suitable response. A failed execution or a parsing mistake can affect an automatic result. Inspect the saved answer and trace when interpreting a score.

For unsupported or hallucinated claims, generate a judgment form by adding `--write-judgments evaluation/local-claims.json` to the summarize command. A reviewer records actual claim counts and unsupported counts against the trace. Run summarize again with `--judgments evaluation/local-claims.json` to include these measurements. Until then, the unsupported-claim rate is unmeasured.

## Implementation sequence

| Phase | Deliverable |
| --- | --- |
| 1 | Verify the installed Ollama model with a live statistical tool call |
| 2 | Implement CSV and XLSX loading, profiles, statistical tools, tables, and charts with unit tests |
| 3 | Bound the Ollama agent loop and exercise it on a real UCI dataset |
| 4 | Add the localhost Streamlit interface and automatic analysis |
| 5 | Integrate the optional DeepSeek provider with explicit consent |
| 6 | Prepare development and held-out questions, review reference answers, and run the benchmark |
| 7 | Verify offline behavior, document limitations, and walk through the application |

## Development assistance

OpenAI Codex and its Sol 6.2 coding agents assisted with implementation, tests, and developer documentation. The student is responsible for reviewing and understanding the code, reviewing evaluation questions and reference answers, and writing their academic report independently.
