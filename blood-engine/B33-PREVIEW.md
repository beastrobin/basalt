# Blood Basalt v0.12.0-B.33 (source preview)

Host HTTP intake tracing is now available on the serial Qwen4 route, with explicit startup opt-in, authenticated export, a bounded ring and a finite event schema. The recorder does not collect request bodies, credentials, token IDs or native device state. Cache clearing on a loaded engine still returns an honest unsupported 501.

Validation: 22/22 CPU mock wire checks; 12/12 real single-card Qwen4 NVFP4 serial checks, including authenticated trace export, forbidden inputs, correct usage, identical generated IDs before and after the control requests, and GPU memory release. The trace contained actual models and chat route events. The test used the new frontend with unchanged, previously validated B.32 native dependencies. The other wired owner routes retain controlled/source evidence only. No throughput comparison, engine-cache-clear success, or full-family real-model claim.

CUDA kernels are unchanged. This is an incremental source-only preview, not the final performance release.
