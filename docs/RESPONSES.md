# Responses API

Use `POST /v1/responses` on the running server. The request uses the active model.
If you supply `model`, use the identifier returned by `GET /v1/models`. Include the
configured API key when authentication is enabled.

```sh
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello","max_output_tokens":256,"stream":true}'
```

## Request fields

| Field | Meaning |
| --- | --- |
| `input` | A string or an array of messages and supported image items |
| `instructions` | Optional system instructions |
| `max_output_tokens` | Positive integer output limit |
| `temperature` | Nonnegative sampling temperature |
| `top_p` | Sampling threshold greater than zero and at most one |
| `stream` | Set to `true` for server-sent events |

Without streaming, read `output_text` and `usage` from the JSON response. A streaming
client should consume text deltas until the completion event. Send the relevant history
in each request. Use `/v1/chat/completions` for chat-specific reasoning controls.

Invalid input or a mismatched active model returns HTTP 400. Check `/health` if
the runtime is unavailable. See the [server implementation](../maya_app/serve/http_server.py)
and [server tests](../tests/maya-core/test_maya_app_serve_h16.py).
