# Image UUID references

An OpenAI `image_url` or Responses `input_image` block can include `uuid` (a
nonempty string, at most 256 characters). Its first successfully decoded image
payload is retained for that caller. Send the same UUID with `image_url: null`
to reuse it. A reference can also follow its registration in the same request.
Unknown or evicted references return HTTP 400 before streaming:
`Cache miss for image at index N but data is not provided.` Resend image bytes
to recover. An existing binding keeps its first bytes when bytes are resent.

A validated Maya inference session owns its namespace. Otherwise the accepted
inference and control credentials have separate namespaces when their values differ. Clients sharing
a credential share a namespace. A JSON identifier cannot select the owner.
Anonymous requests receive a random bearer token in `X-Maya-Image-Session`;
return this header for later requests in that conversation. Treat it as secret.
Omitting it starts a separate namespace. Session authorization is checked anew
on every HTTP request. Image references never grant inference authorization.

Each server retains at most 64 entries and 64 MiB of encoded image payloads
across all callers, with least recently used eviction. References share one
budget; new callers do not multiply it. Restart clears entries. UUIDs are scoped
to this server, not a model: payloads are decoded and counted for the current
runtime on every request under the normal request image budgets. No GPU state
is cached. Without a UUID the existing image path is unchanged. No token-output
or performance equivalence across engine builds is asserted.
