# Upgrade decisions (v2)

## Research (sources)
- EDA tool comparison, large-data and comparison features: https://towardsdatascience.com/comparing-five-most-popular-eda-tools-dccdef05aa4c/ , https://realpython.com/ydata-profiling-eda/ , https://dev.to/dataroots/streamlining-data-exploration-a-comparison-of-profiling-tools-for-effective-eda-160p (third-party blogs: ydata-profiling is slow and heavy above ~100K rows and recommends sampling; Sweetviz's best-known strength is two-dataset comparison; D-Tale needs a running server).
- Drift defaults (KS numeric, chi-square categorical, PSI threshold 0.1; drift tests ignore missing-rate changes): https://docs.evidentlyai.com/user-guide/customization/options-for-statistical-tests
- OpenAI model IDs: https://developers.openai.com/api/docs/models.md (lists GPT-6.2 Astra as default, GPT-6 Luna as cheap; the page only states exact API IDs for one model, so `gpt-6.2-astra` / `gpt-6-luna` are inferred from slugs). `gpt-4.1` is no longer listed. Mitigation: the model field is free text and a 404 gives a clear message.
- Persona: an analyst or data owner who receives a new monthly extract and must answer "is this file fine, did it change, and what rules should it satisfy?" without writing code.

## Elephant / goldfish table

| Item | Elephant (repo constraints) | Goldfish (10-second value) | Verdict |
|---|---|---|---|
| One-click report, findings, target drivers | Works, tested; pure pandas/sklearn | Immediately clear | KEEP |
| 200k-row cap by random sample on whole-file pandas load | 1M+ rows in memory risks the ~1 GB limit; python-engine sniffing is slow | Users do upload big files | IMPROVE: chunked sampled CSV read, true row count disclosed in finding |
| Drift / comparison of two files | No existing path; scipy already present | Sweetviz's best-known feature; monthly use case | ADD (PSI, KS, chi-square, findings) |
| Rules export (pandera / Great Expectations) | Rules derivable from existing profile; no new heavy dep (pandera only in dev/CI) | Turns a one-off report into a reusable check | ADD (+ validate another file) |
| Editable model field, OpenAI IDs, 404 error | Hardcoded `gpt-4.1` stale | Wrong model ID = broken summary | IMPROVE |
| PDF export | Needs reportlab/fpdf + chart layout; HTML already prints to PDF in the browser | Marginal | CUT |
| Interaction warnings (ydata) | Collinearity and top-relationship findings already exist | Partly covered | KEEP (existing) |
| Markdown / HTML export | Works | Fine | KEEP |
