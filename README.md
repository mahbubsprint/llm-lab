# llm-lab

A raw-HTTP client for the Gemini API. No SDK — an LLM call is an HTTP POST, and this
is built to make that plain.

Exercise 1 of a self-directed AI engineering course.

## What it does

Takes messy order text and returns structured fields:

```
$ uv run llm-lab

input: hiya - order 4471 went out to Jane Okafor last friday 28 nov,
       2 x blue mug and a teapot, came to 34.97 quid, sending to Leeds

customer: Jane Okafor
items: 2 x blue mug and a teapot
total: 34.97
currency: GBP
date: unknown
city: Leeds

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

### Extraction accuracy

One failure worth recording: `date` came back as `unknown` for "last friday 28 nov".
The system prompt says *never guess*, and the input has no year — so `unknown` is
arguably correct behaviour, but it is still a field the system failed to fill.
A production version would pass the current date in the prompt so relative dates
can be resolved.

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

## What I would do differently

- Parse extraction output into a validated structure rather than returning text.
  Line-based parsing breaks the moment the model adds a preamble. (Pydantic, next.)
- Retry on 429 with backoff. A free-tier rate limit currently fails the whole run.
- Reuse a single `httpx.Client` instead of one connection per call.
- Pass the current date into the prompt so relative dates resolve.

## Not included

No API key, no `.env`. Keys live in the environment; `.env.example` documents what
is needed.
