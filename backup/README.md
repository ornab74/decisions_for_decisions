# Original H200 snapshot

The inventory covers every project file in `/opt/decision` except installed packages and bytecode caches. The GPU host calculated the byte counts and SHA-256 digests before transfer. The 30 originals total 7,236,605,789 bytes. The training and deployed source trees differ. Both are preserved.

- [Run archive](h200-run.tar.gz) contains the exact training source, command output, both model reports, sample responses, vision checkpoint, deployment source, original deployment bundle, Waitress wheel and transfer helper. It also contains the original systemd unit, interpreter version, installed project dependency versions and an internal inventory. This is an archive for inspection. Do not start the old transfer helper.
- [Trained H200 checkpoint](../h200/model.pt) is already stored in Git. The restore script puts it back in `decision/run/model.pt`. Every other file in that run is checked against its second copy under `h200/`.
- [Base model checksum](../SHA256SUMS.base) identifies the 7,160,799,872-byte third-party file by TheBloke. [Meta's license](../h200/LICENSE), [required notice](../h200/Notice) and [use policy](../h200/USE_POLICY.md) apply. The restore command can fetch and verify the exact file from its original distribution.
- [Original environment](h200-environment.txt) records the versions in the node's separate dependencies directory. Machine credentials, the cloud token, SSH material, local access keys, service credentials, OS, virtual environments and generated caches are excluded. Generate new keys for any future service.

From the repository root with Python 3.11 or newer, choose one method.

```sh
# Verify without creating a second copy of the model
python scripts/restore_h200.py --check --base /path/to/llama.bin

# Restore into an unused directory using the exact original base
python scripts/restore_h200.py --out ../restored-h200 --base /path/to/llama.bin

# Alternatively, fetch the base from the original distributor and restore
python scripts/restore_h200.py --out ../restored-h200 --download-base
```

An existing base needs about 7.3 GB of additional space for a full restore. A new download plus restore needs about 14.5 GB. The script checks every byte count and digest, verifies the original reports and puts [the replay script](replay.sh) outside the restored project. Downloading and restoring never create a server or launch a training job.

For a separate research reproduction on a compatible machine, install Python 3.12, NumPy 2.2.6 and PyTorch 2.7.1 with CUDA 12.6. The original hardware used BF16 on one NVIDIA H200. From the restored root, `bash replay.sh` runs the three original training, vision and prediction commands with output redirected to `decision/replay`. Floating point differences across drivers and hardware can affect the resulting weights. Use the preserved checkpoint for exact inference.

## Independent GitHub copy

The [backup release](https://github.com/ornab74/decisions_for_decisions/releases/tag/h200-backup-v1) holds the project archive, original checkpoint, inventory and a second distribution of the pinned Llama base under its own license. The [verification record](verification.json) lists the 15 downloaded assets and the restoration check completed before removal of the H200. The project copy was checked against the original inventory and the decompressed base was verified across all eight parts.

Use the **v1.0.0 source or newer** for the join script, which was added after the original inventory tag. Download all eight `llama-2-7b-q8-*.zip` files and `LLAMA-PARTS.sha256` into a directory called `parts`. Keep the files zipped. In the source checkout, choose a fresh output path for the reassembled base.

```bash
(cd parts && sha256sum -c LLAMA-PARTS.sha256)
python scripts/base_parts.py join parts --base llama.bin
python scripts/restore_h200.py --check --base llama.bin
python scripts/restore_h200.py --out ../restored-h200 --base llama.bin
```

The Python join command works on Windows as well. It checks every expected payload length and the complete base SHA-256 before creating the final hard link. Budget at least 23 GB if keeping the parts, the joined base and the restored tree simultaneously. No compute resources are provisioned by any of these commands.
