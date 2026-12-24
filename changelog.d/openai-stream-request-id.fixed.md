- **Streamed OpenAI-compatible calls now carry `X-Maxim-Request-Id`**, as non-streamed calls already did, so a proxy or
  server log can join a streamed call to the rest of its run. `utils/http.py::stream_post` also accepts `content=` raw
  bytes, for callers that must forward a body unchanged; `request`, `stream_post` and `fetch_url` now refuse `json=` and `content=`
  together (httpx silently dropped `json`); and `utils/http.py::unregister_endpoint` removes an endpoint and closes its
  client.
