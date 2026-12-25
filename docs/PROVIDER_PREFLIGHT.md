# Provider preflight | Offline by default

The default smoke command uses local doubles. Offline tests intercept Gemini and Mistral HTTP requests using synthetic credentials and a Pinecone double. The CLI never provisions an index or sends corpus text. Results report timings and sanitized status codes. A successful scope does not imply a successful full live workflow.

| Role | Configuration | Evidence |
|---|---|---|
| Gemini planner | GEMINI_CHAT_MODEL defaults to gemini-3.1-flash-lite | The user-run Gemini smoke returned a confirm tool call. One integrated Terminal review passed for STU-004. The [browser flow](../README.md#live-browser-reviews) uses separate spending approval. |
| Gemini embeddings | GEMINI_EMBEDDING_MODEL defaults to gemini-embedding-2 | Queries and documents request 1,536 values and reject other widths. Prompt 4 verified 45 live vectors and one query. |
| Mistral synthesis | MISTRAL_CHAT_MODEL, previously mistral-small-2603 | The earlier user-run structured response passed. |
| Pinecone | PINECONE_INDEX=siteselect-knowledge | Earlier user-run discovery confirmed 1,536 cosine dense values plus a sparse field. Prompt 4 verified the populated Week 4 namespace. |

The Gemini Developer API uses GEMINI_API_KEY. The Google Gen AI SDK lists model actions and embeds text. LangChain binds the requested tool and validates its returned name and arguments. The smoke never executes the tool. Embedding input uses the question-answering prefix for queries and the document prefix for passages. Stored corpus metadata and text remain unchanged.

## Dry run

Only `knowledge/corpus_sections.json` is read by the ingestion planner. Its exact SHA-256 is pinned in source. Revision changes require review. The 45 records retain original chunk IDs and all metadata including verbatim content. The local manifest contains metadata and hashes in place of duplicate text. No vectors are stored. Record hashes cover the full ID and metadata including text. The manifest hash covers canonical sorted compact UTF-8 JSON without the manifest_sha256 field. Local timings are excluded.

The Gemini plan derives `siteselect-week4-2acf0a2b0d135d9d4d78` from the pinned corpus, model, width and metric. Run `unset PINECONE_NAMESPACE` to remove the previous shell override. The prior manifest is historical. Do not reuse its namespace or mix embeddings across models. The current local preflight export is `artifacts/pinecone-gemini-manifest.json`. A measured export uses a separate filename. Prompt 4 verified initial absence and then published 45 records. The namespace is now occupied as expected. Use the guidance tool for reads. An occupied namespace blocks setup, even if empty. Statistics can lag. Recheck namespace and alias ownership before any future approved ingestion.

## Live scopes require separate authorization

Only private process environment settings are read. No .env file is sourced. Keep API keys out of chat, code and command arguments. Leave PINECONE_NAMESPACE unset for automatic derivation and optionally set WEEK2_NAMESPACE to protect the previous namespace. LIVE alone cannot authorize a request.

| Flag | Required credentials | Requested actions |
|---|---|---|
| --authorize-discovery | All three keys and index name | Describe the index and list Gemini and Mistral models. Only the first Gemini page is checked. |
| --authorize-pinecone-only | PINECONE_API_KEY and index name | Describe the index and read namespace statistics. |
| --authorize-gemini-only | GEMINI_API_KEY | List models, request one short embedding, then one forced tool call if the vector passes. Potentially billable. |
| --authorize-live-smoke | All three keys, index name and MISTRAL_CHAT_MODEL | Combined checks including Gemini inference and a Mistral structured response. Potentially billable. |

Only after approval, use the relevant flag with `PROVIDER_MODE=LIVE .venv/bin/python scripts/provider_smoke.py`. The CLI does not automatically repeat a failed run. Missing model actions block inference. The Gemini embedding and chat probes require embedContent and generateContent respectively. Discovery alone cannot verify forced function calls. A standalone provider check reports scope_passed and leaves live_verified false.

## Before any write

1. Review the measured plan and sanitized probe report. An unavailable index, failed authorization or inconclusive check never authorizes provisioning.
2. Confirm the index supports the intended vector query API and externally supplied dense vectors. Require readiness, compatible metadata filters, cosine distance ranking and the measured width. Use the same Gemini model and dimension for queries and documents. The local width of 1536 is simulated. Regenerate and review the plan if anything differs. Reuse only after confirming Week 2 isolation and an unused destination. Do not modify the Week 2 namespace.
3. If incompatible, propose a separate managed on-demand dense vector index, for example AWS us-east-1 if supported by the account, with cosine metric and measured width. Obtain explicit approval for the index name, deployment, region and spending cap before creation. Never delete, recreate or modify an existing index.
4. Request separate approval to embed the 45 released sections and upsert exactly their stable IDs to the approved namespace. Recheck the destination immediately beforehand. Any verification queries also need to be included in the approved scope. These operations are separate from the smoke command. The authorized Prompt 4 publication is complete.

No paid activity was performed in the offline migration. Prompt 4 subsequently used live Gemini and Pinecone services. Potential charges depend on model usage and the Pinecone plan. Review [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Pinecone pricing](https://www.pinecone.io/pricing/) before approving paid operations.

## Technical references

- [Gemini embeddings and task formats](https://ai.google.dev/gemini-api/docs/embeddings)
- [Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
- [Mistral structured output](https://docs.mistral.ai/capabilities/structured_output/custom)
- [Pinecone vector queries](https://docs.pinecone.io/reference/api/2025-10/data-plane/query)
