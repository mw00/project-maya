# Optional projection for DeepSeek V4.1 Flash 1214

[karminski/deepseek-v4.1-flash-1214-issue-pov](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov)
reported that a short greeting can turn into an unrelated fragment after “How can”.
**The diagnosis, projection method and fitted chat and thinking directions are karminski’s work.**
See the [original report](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov/blob/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/results/final_report_zh.md)
and the [MIT license](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov/blob/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/LICENSE).
Maya implements the projection in its own GPU kernels. The basis is external.

## Try it

1. Download [subspace_L15_1214.pt](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov/blob/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/results/fix/subspace_L15_1214.pt)
   from the original project. Keep its license with any redistributed copy.
2. Run `python3 tools/ds4/extract_howcan.py subspace_L15_1214.pt howcan.f32`.
   This reads one ZIP member, checks its SHA-256 and writes a new 163840-byte file.
3. Set `MAYA_DS4_HOWCAN_BASIS` to the absolute path of that file in the engine environment
   and restart Maya. Check stderr for `1214 How can projection enabled`. Unset and restart to disable.
   A missing or mismatched file fails startup when the option is set.

Only use this on 1214. The shape check cannot distinguish other releases with the same geometry.
The engine removes two components from the concatenated four HC residuals after layer 15
(zero-based), before the next layer consumes them. It does this for every token during prefill
and decode. This may affect unrelated tasks. The option defaults off, separates saved session
identities and leaves model files untouched.

## Compare on the same model

Send a single user message `Hi` without a system message to chat completions. Set
`reasoning_effort` to `none`, `chat_template_kwargs.enable_thinking` to false,
`temperature` to 0 and `max_tokens` to 40. Check for repeated words, a broken line or
stray markup after “How can”. Repeat with the option enabled. See experiment I in the
original project for a temperature sweep. Also compare representative workloads, long prompts
and generation speed before adopting this setting.
