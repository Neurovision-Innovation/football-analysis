# Vision launcher verification

Verification ran on Linux with PowerShell 7.6.9. The baseline was the main commit that merged the source intake and LLM coaching changes from PR #1.

| Check | Result | Reproduction |
|---|---|---|
| Frontend production build | Passed, 27 modules transformed | `npm ci && npm run build` |
| Timeline and source regression tests | Passed, 8 of 8. Covers cue timing, interpolation, cuts, actor anchors, source offsets, calibration projection, legacy import, and source URL handling. | `npm test` |
| Backend provider protocol tests | Passed, 3 of 3. Covers model inventory, authenticated requests, evidence links, and rejecting unsupported references and URL credentials. | `python -m unittest discover -s tests -p 'test_*.py'` after installing requirements |
| Launcher syntax and artifact integrity | Passed. PowerShell parsed the script and agreed with a known SHA-256 vector while rejecting a bad digest. | `python tools/test_vision_launcher.py` |
| Launcher HTTP and image contract | Passed against an isolated loopback fixture. The launcher reused the expected alias, sent a PNG with a text prompt, surfaced the reply, and rejected a different model alias on the occupied port. | `python tools/test_vision_launcher.py` |
| Model metadata | The four filenames, byte counts and SHA-256 values were checked against the official Qwen Hugging Face model tree metadata. | Compare the entries in the launcher with the Qwen 2B and 8B GGUF model trees. |

PR #1 also passed a Chromium workflow check before merge covering blank startup, Veo link registration, YouTube embed configuration, a new local recording, actual local analysis, and coaching model selection, report and source seek against a test endpoint. The launcher PR changes the README, launcher, verification script and this report. Application code and its existing workflows are inherited unchanged from PR #1.

## Windows CUDA acceptance

Installation of the Windows CUDA runtime, offload performance, real vision inference and long-context capacity on the 6 GB card require testing on the target machine. There was no access to that GPU from the verification environment. Run the launcher with an authorized image and inspect both its printed response and the llama.cpp startup logs for detected CUDA devices, layer offload and context allocation. To qualify a context size, send a representative long prompt with the desired number of images and measure memory and response time. A successful short image request establishes the image path and provider readiness. It cannot establish sustained long-context capacity.
