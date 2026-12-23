# LexiCore

## Architecture and current behavior

FastAPI mounts app/api/endpoints.py under /api/v1. Ingestion uses the chunker and vector database. Search retrieves context and query passes it to the synthesizer.

## Interfaces, data and deployment

Start Qdrant on port 6333 and configure QDRANT_HOST, QDRANT_PORT and OPENROUTER_API_KEY locally. Exercise /api/v1/ingest, /search and /query in that order using synthetic documents.

## Troubleshooting

For an empty response, isolate retrieval before inference. Check the configured model against the provider catalog. The RAGAS benchmark uses external services and may consume quota.

## Next validation

Add an offline retrieval fixture and compare its source identifiers before tuning the model.

## Local workflow

Run `make help` at the repository root for the available commands. Use `make doctor` to check prerequisites and `make check` for local validation. A source backup made with `make backup` includes committed Git history only. Keep separate copies of uncommitted files and private runtime data.
