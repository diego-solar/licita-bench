# licita-bench

An open benchmark for structured extraction from Chilean public tenders, built on [Mercado Público](https://www.mercadopublico.cl) open data.

Chile publishes every public tender as monthly bulk files. Each tender comes with a free-text name and description, plus structured fields that the buying agency fills in: whether it's public works, the product categories, the buyer's region, the contract duration. licita-bench asks an LLM to recover those structured fields from the text alone and scores it against what the portal recorded. You get a field-level eval with no hand labeling, and every number is reproducible from committed files.

## Why

- **For people who use procurement data.** Many tenders are miscategorized, have no duration, or sit under a region that differs from where the work happens. A model that reads the text is one way to find and fix those records. This bench measures how far you can trust it.
- **For eval practice.** The portal's structured fields are *silver* labels. They're free and plentiful, but they aren't ground truth. The bench reports model-vs-silver agreement. A planned hand audit will measure how noisy silver itself is, so the two sources of error stay separate.

Existing Mercado Público projects are API clients and SDKs. This one is about data contracts and evaluation.

## Results

Agreement with silver on the 300 tenders of 2025-3, with 95% Wilson intervals. `licita eval bench/inputs-2025-3.jsonl` prints every metric from the committed predictions except micro-F1, which `licita compare` prints.

| Metric | TF-IDF baseline | Neighbours only | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` with neighbours |
| --- | --- | --- | --- | --- |
| Valid outputs | 300/300 | 300/300 | 300/300 | 300/300 |
| `rubros` micro precision | 0.65 [0.60, 0.70] | 0.54 [0.49, 0.59] | 0.46 [0.42, 0.51] | 0.59 [0.54, 0.64] |
| `rubros` micro recall | 0.61 [0.56, 0.66] | 0.56 [0.51, 0.61] | 0.52 [0.47, 0.57] | 0.64 [0.59, 0.69] |
| `rubros` micro-F1 | 0.632 | 0.550 | 0.492 | 0.615 |
| `is_works` precision | 0.88 [0.53, 0.98] | n/a | 0.52 [0.33, 0.71] | 0.63 [0.41, 0.81] |
| `is_works` recall | 0.50 [0.27, 0.73] | n/a | 0.86 [0.60, 0.96] | 0.86 [0.60, 0.96] |
| `region` accuracy | **0.80** [0.75, 0.84] | n/a | 0.53 [0.47, 0.58] | 0.55 [0.50, 0.61] |
| `region` abstained | 0 | n/a | 0.45 [0.39, 0.50] | 0.42 [0.36, 0.47] |
| `duration_months` within ±0.5 | 0.16 [0.11, 0.23] | n/a | 0.18 [0.12, 0.25] | 0.18 [0.12, 0.25] |
| `duration_months` invented | 0.01 [0.00, 0.05] | n/a | 0.07 [0.04, 0.12] | 0.05 [0.03, 0.10] |
| Cost per 1,000 tenders | 0 | 0 | US$0.57 | US$1.00 |

Bold marks a lead over every other column whose intervals don't overlap. The neighbours-only arm predicts `rubros` alone, so ignore the other fields that `licita eval` prints for it. The costs use the paid list price of December 2026, US$0.30 per million input tokens and US$2.50 per million output tokens. The plain Gemini run used 443,930 input and 15,227 output tokens. The run with neighbours used 847,005 and 17,801. The last two columns differ only in the prompt: the run with neighbours adds the past tenders and a few lines on how to use them, as the [retrieval arm](#retrieval-arm) section explains.

- **The baseline agrees with the portal's categories more often than plain Gemini does.** Part of that lead may be learned coding habits. The portal files a driving course (`1080157-1-L125`) under "MAQUINARIA PARA GENERACIÓN Y DISTRIBUCIÓN DE ENERGÍA", and plain Gemini's answer, education and training, counts as a miss. The hand audit has to measure how often that happens.
- **Gemini rarely names a wrong region.** Without neighbours, it answers 166 of 300 rows and matches silver on 158 of them. It leaves the rest null, as the prompt asks when the text names no region.
- **The works figures rest on 14 tenders,** so they don't separate the models.

## Quickstart

```bash
pip install -e ".[dev]"                        # or ".[anthropic]" for Claude runs, or no extra for local-only runs
pytest -q

licita build 2025-3 -n 300                     # downloads the month (~19 MB), samples 300 awarded tenders
licita extract bench/inputs-2025-3.jsonl --model anthropic:claude-opus-5-5 --limit 50   # needs ANTHROPIC_API_KEY
licita extract bench/inputs-2025-3.jsonl --model ollama:qwen2.5:3b --limit 30           # local, no key
licita eval bench/inputs-2025-3.jsonl          # scores every file in bench/predictions/, no API key needed
```

`extract` caches one JSON line per tender under `bench/predictions/<provider>-<model>.<request hash>.jsonl`. Reruns only call the model for rows that are missing or that failed. The hash covers the prompt, the schema and the request options, so changing any of them starts a new file. A per-minute rate limit is waited out. A spent daily quota stops the run, and the same command resumes it after the reset.

`--limit` runs a fixed random sample of the bench, and a larger limit extends a smaller one. Only 14 of the 300 tenders are works, so a small sample says little about `is_works` precision and recall.

## Model providers

`--model` (or `LICITA_MODEL`) is `<provider>:<model>`. Endpoints and keys come from the environment.

| Provider | Example spec | Environment |
| --- | --- | --- |
| `anthropic` | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY`, via the Anthropic SDK |
| `gemini` | `gemini:gemini-3.5-flash-lite` | `GEMINI_API_KEY`, via Gemini's OpenAI-compatible endpoint. On the free tier, Google may use the prompts to improve its products |
| `ollama` | `ollama:qwen2.5:3b` | `OLLAMA_BASE_URL`, default `http://localhost:11434/v1` |
| `llamacpp` | `llamacpp:qwen2.5-3b` | `LLAMACPP_BASE_URL`, default `http://localhost:8080/v1`; `LLAMACPP_API_KEY` if llama-server runs with `--api-key`. llama-server serves one model whatever the request names, so start it with `--alias` equal to the spec's model |
| `openai` | `openai:<model>` | `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for any other OpenAI-compatible server |

OpenAI-compatible providers get the `TenderProfile` JSON schema twice: as `response_format`, which local servers enforce as a decoding grammar, and as text in the system prompt, because a grammar alone never shows the model the 58 rubro names. Each reply is validated with Pydantic at the boundary. The module docstring of `extract.py` maps each provider's stop reasons to the four outcomes. Local servers never refuse, so their refusal rate is 0 by construction.

## Data source

The source is ChileCompra's Descarga Masiva, `https://transparenciachc.blob.core.windows.net/lic-da/{year}-{month}.zip`. It needs no credentials. One zipped CSV per month, `;`-delimited, cp1252-encoded. One row is a tender × line item × offer, so a single month holds about 177k rows for about 8.5k tenders.

## Data contracts

`src/licita_bench/contracts.py` parses the raw rows once, at the boundary, into `Tender → LineItem → Offer`. Each quirk below has a test in `tests/test_contracts.py`.

| Quirk in the raw file | Contract |
| --- | --- |
| cp1252 with a few bytes cp1252 can't decode (double-encoded UTF-8) | decode with replacement and count those bytes in the build manifest |
| Template keys such as `AwardCriteria.Text5` in `CriteriosEvaluacion` | dropped from `evaluation_criteria` |
| `Estado Oferta` (accepted/rejected) vs `Oferta seleccionada` (won) | separate `accepted` and `selected` flags: a bidder is not a supplier |
| `Readjudicada en Id …` appended to the name | `readjudicated_as` |
| Region names with trailing spaces and variant spellings | one of 16 canonical regions, or null |
| Duration as amount + numeric unit code | `duration_months`. Code 2 = days and code 4 = months, inferred from values and matching text. Codes 1 and 3 are unmapped and become null |
| `Obras` coded `0`/`2` | `is_works: bool` |
| Category (`Rubro1`) outside the known taxonomy | validation error, so a taxonomy change fails loudly |

## What gets scored

The model sees `<name>` and `<description>` and returns a Pydantic `TenderProfile` through structured outputs:

| Field | Silver source | Metrics |
| --- | --- | --- |
| `is_works` | `Obras` | accuracy, precision, recall (works is about 5% of tenders) |
| `rubros` | set of `Rubro1` over line items (58 categories) | exact-set match, micro precision/recall |
| `region` | `RegionUnidad` of the buying unit | accuracy and abstention, over rows with a known region |
| `duration_months` | `TiempoDuracionContrato` + unit | within ±0.5 months, abstention, and *invented* (a value predicted where silver has none) |

Field metrics are computed over rows with a valid prediction. Refusals, schema failures, API errors and missing rows are reported as separate outcome rates. Every rate carries a 95% Wilson interval. No refusal fallback is configured, because a fallback would silently swap the model under test.

## Supervised baseline

Silver labels are free, so a plain classifier can learn them from other months. `licita baseline` is that classifier. It gives the bench a floor: an LLM that can't beat it on a field adds nothing there.

```bash
pip install -e ".[baseline]"                   # scikit-learn, kept out of the core deps
licita baseline bench/inputs-2025-3.jsonl      # downloads 2024-10..2025-2 (~95 MB), trains, writes bench/predictions/baseline-tfidf-lr.jsonl
```

It reads only the name and description, which is the text the LLM gets. It uses TF-IDF over word 1–2-grams and character 3–5-grams, then logistic regression: one-vs-rest for `rubros` and `region`, binary for `is_works`. `duration_months` comes from a regex that reads the first `N meses`, `N días` or `N años` in the text, and abstains when there's none. It trains on awarded tenders from 2024-10 to 2025-1, then tunes the rubro threshold for micro-F1 on 2025-2, which it holds out. Then it refits on all five months, about 42k tenders. A full run takes about 12 minutes on a laptop CPU, almost all of it fitting; predicting 300 rows takes half a second. The bench is never used for tuning, and bench codes are dropped from training. `bench/baseline-2025-3.manifest.json` records the training size, the threshold, timings, and each bench row's cosine similarity to its nearest training tender. Repeat tenders across months make that similarity high.

Its agreement with silver overstates its accuracy, because it learns silver's coding habits, errors included. When a buyer files pest control (`1002588-19-LP25`) under "SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO", the classifier learns to do the same, and silver then counts that as a hit. An LLM that reads the text correctly is marked wrong on that row. Where the baseline beats an LLM, part of the gap can be this inherited noise, not better reading. The hand audit is what separates the two.

The baseline never abstains on `region`. It learns which buyer names go with which region, and silver is the buyer's region. The LLM prompt asks for null when the text doesn't name a region, so compare `region.accuracy` together with `region.abstained`.

## Retrieval arm

Does Gemini agree with the portal's `rubros` more often when it can see how similar past tenders were filed? `licita neighbours` finds each bench tender's 10 most similar awarded tenders from 2024-10 to 2025-2. It compares name and description by TF-IDF cosine over word 1–2-grams, and bench codes are dropped first. `licita extract --neighbours` then puts those 10 in the prompt, each with its name, its description cut at 500 characters, and its portal rubros. The prompt says that the portal's rubros can be wrong and that the model should judge the tender itself. The model, the options and the 300 tenders are the same as in the plain run.

A third arm uses no LLM. It picks every rubro that holds at least a tuned share of the 10 neighbours' total similarity. It shows how much the retrieved labels explain on their own. `k` (at most 10) and the share were tuned on 2025-2, which gave `k` = 10 and 0.30.

```bash
licita extract bench/inputs-2025-3.jsonl --model gemini:gemini-3.5-flash-lite --neighbours bench/neighbours-2025-3.jsonl   # needs GEMINI_API_KEY
licita neighbours bench/inputs-2025-3.jsonl    # rebuilds the neighbours file and the vote, needs ".[baseline]"
```

### Analysis plan

This plan, the prompt and `k` were committed in `91b378d`, before any Gemini call with neighbours.

- **Primary:** `rubros` micro-F1 of Gemini with neighbours minus plain Gemini. The 95% interval is a paired percentile bootstrap over tenders, with 10,000 resamples and a fixed seed.
- **Secondary:** the same difference against the neighbours-only vote and against the TF-IDF baseline.
- **Near duplicates:** both are repeated without the 11 tenders whose nearest past tender has a cosine of 0.9 or more in the retrieval's own TF-IDF space.
- **Failures:** a tender with no valid prediction counts as no rubros. The outcome counts are reported.
- The run is one pass over the 300. Neither the prompt nor `k` is changed after seeing bench results.

### Result

With neighbours in the prompt, Gemini agrees with the portal's `rubros` more often than without them.

| `rubros` micro-F1 of Gemini with neighbours, minus | All 300 tenders | Without the 11 near duplicates |
| --- | --- | --- |
| plain Gemini (primary) | +0.123 [+0.087, +0.159] | +0.120 [+0.085, +0.156] |
| neighbours-only vote | +0.065 [+0.011, +0.117] | +0.073 [+0.017, +0.127] |
| TF-IDF baseline | -0.018 [-0.062, +0.029] | -0.010 [-0.055, +0.038] |

This command prints the table from the committed predictions, with no key:

```bash
licita compare bench/inputs-2025-3.jsonl \
  bench/predictions/gemini-gemini-3.5-flash-lite.neighbours.47873378.jsonl \
  bench/predictions/gemini-gemini-3.5-flash-lite.0a834e50.jsonl \
  bench/predictions/neighbours-vote.jsonl \
  bench/predictions/baseline-tfidf-lr.jsonl \
  --neighbours bench/neighbours-2025-3.jsonl
```

- **The gain may be copied noise.** Agreement with silver is not accuracy. The neighbours carry the portal's own coding habits and mistakes, and a model that repeats them scores higher here without reading any better. A count made after the run doesn't rule that out. Gemini gained 53 silver rubros and lost 10, and all 53 were among the neighbours' labels. The hand audit is what can settle it.
- **Gemini beats a vote over the same 10 neighbours, but not clearly a wider vote.** Of the vote sizes tried up to 50, 30 neighbours scores best on 2025-2. Against that vote, the lead is +0.037 [-0.017, +0.089]. This check was made after the run and is not in the plan, and the committed commands don't print it.
- **There is no measurable difference from the TF-IDF baseline.** The interval includes zero with and without the near duplicates, and the baseline makes no API calls.
- **This is one run of one model.** Gemini's temperature is not pinned, so a second run would differ somewhat. Nothing here says how another model would respond to neighbours.

## Known limits of the silver labels

- `region` is the buying unit's region. A ministry in Santiago can tender work in Aysén.
- `duration_months` is often set in the attached bases, not in the description. When the model abstains on those rows, it's behaving correctly.
- `rubros` comes from item-level product codes the buyer picked. A buyer can pick the wrong code.

That's why agreement with silver is a lower bound on accuracy in some cases and an upper bound in others. Separating the two is the job of the hand audit on the roadmap.

## Roadmap

- [ ] Hand-audit ~150 rows to estimate silver noise per field
- [ ] Stratify the sample toward works tenders (14 of 300 today, so `is_works` precision and recall have wide intervals)
- [ ] Map duration unit codes 1 and 3 once text evidence settles them
- [ ] Results table across Claude models and effort levels, with cost per 1k tenders
- [ ] Batch API runs for the full month
- [ ] More months, and a drift check on the taxonomy and column set

## License

MIT for code. Tender data is public information published by ChileCompra.
