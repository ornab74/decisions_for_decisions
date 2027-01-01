## Destination inputs now reach Llama 2 7B directly

Enter a city or coordinates. Road review 3.0 sends the resolved place, local clock and 81 simulated cell vectors through every transformer block. A simultaneous nearby-only control shows how the direct long links change the result. The desktop and terminal display centre logits, band scores, the scan ID and a digest of the raw spatial output.

The earlier destination method ran the same 28 scene prompts on each scan. The new estimate describes **simulated queue occupancy in six minutes**. The five-field scene model remains available separately.

| Platform | Asset |
|---|---|
| Windows x64 | `RoadReview-3.0.0-Windows-x64-setup.exe` or `RoadReview-3.0.0-Windows-x64-portable.zip` |
| Linux x64 | `RoadReview-3.0.0-Linux-x64.tar.gz` |
| Linux ARM64 | `RoadReview-3.0.0-Linux-arm64.tar.gz` |
| Source, research and training | `RoadReview-source.zip` |
| New head, report and exact synthetic inputs | `RoadReview-spatial.zip` |

Verify downloads against `SHA256SUMS.txt`. Keep the extracted folder together. Linux archives include an optional `install.sh`. Open **Models**, review the Llama terms, select a processor and choose **Install and activate**. Allow 12 GB free for a CPU setup or 26 GB for CUDA. If you already have the version 2 model files, select **Verify and use existing installation**. The new spatial head comes with this version. Restart old signed services.

For controlled scans launch `./RoadReview gui --at 2027-01-01T06:30Z --receipts scans` on Linux or `.\RoadReview.exe gui --at 2027-01-01T06:30Z --receipts scans` on Windows. Omit the arguments for the current time and no saved receipts. The optional receipts include resolved coordinates. The updated NAZA integration uses a signed loopback request.

**Research only.** The city field and training targets are synthetic. No live traffic is observed. Do not use these bands for driving decisions.

[Setup](https://github.com/ornab74/decisions_for_decisions/blob/v3.0.0/LOCAL_SETUP.md) · [Results](https://github.com/ornab74/decisions_for_decisions/blob/v3.0.0/RESULTS.md) · [Spatial model and verification](https://github.com/ornab74/decisions_for_decisions/blob/v3.0.0/docs/SPATIAL.md) · [License](https://github.com/ornab74/decisions_for_decisions/blob/v3.0.0/h200/LICENSE)
