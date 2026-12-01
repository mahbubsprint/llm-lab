# llm-lab

A raw-HTTP client for the Gemini API. No SDK — an LLM call is an HTTP POST, and this
is built to make that plain.

Exercise 1 of a self-directed AI engineering course.

## What it does

Takes messy order text and returns a typed `Order` object — `total` is a `float`,
`date` is a `datetime.date`, and a field the text never mentioned is `None` rather
than the string `"unknown"`:

```
$ uv run llm-lab

input: hiya - order 4471 went out to Jane Okafor last friday 28 nov,
       2 x blue mug and a teapot, came to 34.97 quid, sending to Leeds

customer : Jane Okafor
items    : 2 x blue mug and a teapot
total    : 34.97  (float)
currency : GBP
date     : None  (NoneType)
city     : Leeds

[gemini-3.5-flash-lite] in=165 out=37 total=202 tokens | $0.00014200
```

It also demonstrates multi-turn conversation and runs a determinism experiment
(below).

## Setup

```bash
uv sync
cp .env.example .env     # then add your key from https://aistudio.google.com/apikey
uv run llm-lab
```

## Design

| Module | Responsibility |
|---|---|
| `config.py` | Model, URL, timeout, prices, API key loading |
| `errors.py` | One exception type per failure mode |
| `models.py` | `Usage`, `Answer`, `ChatResult` |
| `prompts.py` | System prompts, built with `textwrap.dedent` |
| `extract.py` | Model text → a validated `Order` |
| `cost.py` | Token counts → USD |
| `client.py` | **The only module that makes HTTP calls** |
| `cli.py` | **The only module that prints** |

Two rules hold the shape: networking lives in one file, and the library never
writes to stdout. Both exist so this can be lifted into a FastAPI service later
without changing the core.

### Failure modes

Each raises a distinct exception with an actionable message:

| Failure | Exception |
|---|---|
| No API key | `MissingApiKeyError` |
| Non-200 response | `ApiResponseError` (carries status + Google's message) |
| 200 with unexpected JSON | `UnexpectedResponseShapeError` |
| Request timed out | `ApiTimeoutError` |
| Could not reach the API | `NetworkError` |

The timeout is explicit at 30s. httpx defaults to 5s, which a long generation
will exceed — producing a failure that looks like a network problem rather than
a configuration one.

### Cost reporting

Every call prints token usage and estimated cost. Output tokens are counted as
`candidatesTokenCount + thoughtsTokenCount` — thinking tokens never appear in the
response text but are billed at the output rate, so omitting them understates
cost silently.

Prices are stored as named constants with the date they were checked. A measured
cost figure means nothing without knowing what prices produced it.

## Measured results

### Determinism: temperature 0 is not a guarantee

The same prompt, five times at each temperature, on `gemini-3.5-flash-lite`:

| Temperature | Distinct answers out of 5 |
|---|---|
| 1.0 | 3 |
| **0.0** | **3** |

**Temperature 0 produced three different answers.** It did not reduce variation at
all in this run.

This was not the expected result. Temperature 0 selects the highest-probability
token at each step, which *should* be reproducible. It wasn't, and the reasons are
on the serving side, not in the sampling: floating-point addition is not
associative, so results shift with how requests are batched on the GPU; mixture-of-
experts routing can vary; and the provider offers no determinism guarantee.

The practical consequence, which is the entire point of the exercise:

> **You cannot test an LLM system with `assertEqual`.** Temperature 0 is not a
> determinism switch. Reliability has to come from evaluation over many samples
> with a scoring function, not from a reproducible output.

### Structured output: a 30% failure rate at temperature 1.0

The same extraction prompt, ten runs, parsed into a typed `Order`:

| | |
|---|---|
| Runs | 10 |
| **Parse failures** | **3 (30%)** |
| Cost | $0.0015 |

All three failed identically — the model stopped early and returned only the first
few fields:

```
  1. FAILED - Missing field(s): currency, date, city
  2. FAILED - Missing field(s): currency, date, city
  8. FAILED - Missing field(s): total, currency, date, city
```

Same prompt, same model, same explicit instruction to return six lines. Seven times
it complied. Three times it did not.

Extraction runs at `temperature=0` for exactly this reason. That is noise reduction,
not a fix — temperature 0 is [not deterministic either](#determinism-temperature-0-is-not-a-guarantee).
The real fix is to stop asking a model to honour a text format and constrain the
output instead.

**This number is the argument for structured output**, measured rather than asserted.

### Extraction accuracy

`date` came back as `unknown` for "last friday 28 nov". The system prompt says
*never guess*, and the input has no year — so `unknown` is arguably correct, but it
is still a field the system failed to fill. A production version would pass the
current date in the prompt so relative dates can be resolved.

### Cost

| | |
|---|---|
| Extraction call | $0.00014 |
| 10-call determinism experiment | $0.00052 |
| Extraction at 10,000/month | ~$1.42 |

`gemini-3.5-flash-lite` at $0.30 / $2.50 per 1M tokens (input / output, checked
2026-12-01). Output is **8× the price of input** on this model, so reply length
matters more than prompt length.

Conversation cost grows quadratically — the API is stateless, so every turn
resends the whole transcript. Measured in the chat demo: turn 1 sent 10 input
tokens, turn 2 sent 41 for a five-word question.

## Quality

```
uv run mypy      # strict, src and tests
uv run pytest    # 30 tests, no network calls
```

Tests replace the HTTP layer with a recorder, so assertions are on the request body
that *would* have been sent rather than on whatever the model happened to reply.
That is the only way to test a non-deterministic system without flaky tests.

One of those tests found a real aliasing bug: `_build_body` put the caller's list
straight into the request body, so `chat()` appending the model's reply afterwards
mutated a body that had already been sent.

## What I would do differently

- Constrain the output format at the API level instead of asking the model to
  honour one and parsing the result. 30% failure is the cost of asking nicely.
- Retry on 429 with backoff. The free tier allows 15 requests per minute and the
  demo exceeds it; there is currently a `time.sleep(5)` standing in for real rate
  limiting.
- Reuse a single `httpx.Client` instead of one connection per call.
- Pass the current date into the prompt so relative dates resolve.

## Not included

No API key, no `.env`. Keys live in the environment; `.env.example` documents what
is needed.
