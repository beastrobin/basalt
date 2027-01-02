# Blood Basalt v0.12.0-B.30 mainline source preview

This preview follows the B.27 inference source. The B.29 CPU family
utilities remain available in their dedicated [source preview](https://github.com/beastrobin/basalt/releases/tag/v0.12.0-B.29).
The tested mainline application source is
`e1dc66034b5f2fbecc3e4538fe0ac5c014f28676`.

- Qwen4 serial speculative decoding includes the Blood reply decision
  and adaptive verification-width checks behind explicit opt-ins.
- The bounded request-specific Blood prefill plan is available on
  serial text and selected Responses and tool routes. The native
  path remains available on failed or unavailable plan consumption.
- Blood selects the authentication candidate span by default; the
  existing native comparison and explicit native fallback remain.
- The selected Qwen4 pack entry points try the Blood reader first.
  The native reader remains the fallback, and a rejected reader is
  closed before the next attempt. The returned handle determines
  the tokenizer table reader.
- The serial slot and raw admission checks remain explicitly enabled
  with `BLOOD_M134_SERIAL=1`. The default keeps the existing
  HTTP and SSE rejection contract.

## Validation

The native stage was tested using the same assembled runtime with
CPU mock HTTP. The recorded checks cover authentication (14),
adaptive width (11), request-bound prefill (14) and MTP slot-policy
comparison (225 assertions). The final frontend was built with
Blood 0.0.30 against the unchanged native stage and passed ten
synthetic checks. They cover Qwen4 tokenization and fallback,
large-table reader selection, absent tokenizer data and loopback
model identity for the FlashNext and DeepSeek4.1 fixtures.

Real inference, device concurrency changes and the 95% performance
target remain separate. The source archive excludes runtime binaries,
model weights and private test artifacts.
