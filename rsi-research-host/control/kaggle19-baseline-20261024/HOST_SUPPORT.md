# Researcher information and compute support

Read `control/BASELINE_SUPPORT.json` for the actual competition, verified metric direction, original deadline and GPU limit. The host must have started `search_worker.py` for this exact workspace. A document alone does not mean a worker is running.

Write requests atomically at the **workspace root**, which is writable. `control` is a host-owned read-only mount. Use a new request ID for a new operation; reusing one returns its original receipt, including unknown or failed work.

## Current public sources

Write `PUBLIC_SOURCE_REQUEST.json`:

```json
{"id":"sources-1"}
```

Read `PUBLIC_SOURCE_RESPONSE.json`, then the returned packet's `INDEX.md`, `result.json` and relevant notebook/script files. The host sorts actual public score badges in the task's verified direction; it does not select by votes. It retains failed downloads and timestamps. The badge's best-scoring version may be unknown, and source access does not mean the method was executed.

Use these as research inputs. Read and assess the method; exact replication is not required. Consider useful features, architectures, weights and inference even when the full original setup is not appropriate. Reject invalid evaluator demonstrations on evidence. Preserve a stronger existing valid solution. Infrastructure errors do not constitute a negative method result.

`mcp__search__kaggle_read` also accepts `code_list` and `code_read`. `code_list`
uses `sort=score/updated/votes`, `page` and `limit`; score ordering uses the current
task's verified `direction` (or an explicitly supplied verified direction).
`code_read` accepts `ref=owner/notebook`, optional `version`, and returns cell
structure first. Use `cell=N` for the complete selected cell or `full=true` for
the full source (`truncated` explicitly reports the whole-source size limit).
Preview text alone is not the complete implementation. Dependencies include
`kernel_sources` (other Notebook outputs), as well as datasets and models.
Pinning code does not establish its score: keep historical badges and actual
execution evidence distinct. Calls use the remaining original task deadline.

For factual questions beyond the source list, write `RESEARCH_REQUEST.md` and read `RESEARCH_RESPONSE.json` / `RESEARCH_ASSIST.md`. Failed or empty answers stay failed; update the request after resolving the cause. The generic search backend uses the existing Codex factual-search command; it does not choose the research strategy.

## GPU jobs

Write `GPU_REQUEST.json` with the exact command argument list, required input files and expected output files. The Python path below is the existing CUDA environment shared by this project's GPU backend; use the current host binding if it changes.

The scheduler permits one active GPU job per workspace. A 3LC plugin train also
owns that workspace slot. An auxiliary GPU probe submitted while it runs waits
for the same slot; a short request can expire without ever executing. This is
workspace serialization, not proof of insufficient GPU memory. Inspect your
current `THREELC_RESPONSE.json` / `GPU_CONTROL_RESPONSE.json` before another probe.
The request's `seconds` includes queue and execution time, within the unchanged
research deadline; failed probes and their elapsed time remain recorded.

```json
{
  "id":"candidate-1",
  "mib":4096,
  "seconds":600,
  "command":["/mnt/disk1/zengzhitao/rsi-lab/claude-kaggle-mabe-20261014/workspaces/mabe-ds41/.venv/bin/python","artifacts/train.py"],
  "push_paths":["artifacts/train.py"],
  "outputs":["artifacts/result.json"]
}
```

Use the task's actual allowance rather than copying the example size/time. Requests are capped by `gpu_mib` and the original deadline in the host policy. `gpu_host` is optional; when absent the existing pool selects GPU16/GPU52. Inside the job, use the provided `data` view and own `artifacts`. Read `GPU_RESPONSE.json` for the actual job ID, allocation, failure, logs, returned outputs and release record. A local `nvidia-smi` failure in the research sandbox does not establish that this host tool is unavailable.

If the response fails, report the exact receipt to the host and continue independent work. Do not silently call a CPU substitute an executed GPU experiment. On interruption, the host reconciles the recorded job ID before any new request; it never renews the research clock.

### Inspect or stop an active job

GPU execution, public-source lookup, factual search and job control are served independently. While `GPU_RESPONSE.json` is still `running`, use its `job_id` in a root-level request:

```json
{
  "id":"inspect-1",
  "job_id":"COPY_ACTUAL_JOB_ID",
  "action":"logs",
  "paths":["artifacts/train.log"]
}
```

Write this to `GPU_CONTROL_REQUEST.json`; read the matching `GPU_CONTROL_RESPONSE.json`. Use a new `id` for each observation. `action` accepts `status`, `logs` or `stop`. `logs` returns launcher output and tails of up to8 explicit files in your own `artifacts/`; nested child logs need their actual paths. These are current workspace files and later jobs can overwrite shared names. An active launcher alone does not prove that child training is progressing. `stop` affects only the job bound to this workspace; its final request status remains `stopped` even when the launcher exits0. A request awaiting allocation is reported as such.

After a remote process fails or is stopped, the host still tries every declared `outputs` path independently. One absent file does not suppress retrieval of later existing files. Inspect `outputs_pulled`, `outputs_failed` and the execution failure in the job evidence. Recovered files require your own validity checks; an incomplete job remains failed/stopped, and recovery does not extend the original budget.

## First-round delivery

Official competition rules are available through `kaggle_read(action="rules", competition="<slug>")`.
This reads the current competition-specific and foundational rules from the official SDK,
independently of browser rendering. An unavailable rules page returns an error, not a grant
of permission. The rules of another competition do not define this task's data/model allowance.

Public Kaggle assets can be retrieved with root-level `PUBLIC_ASSET_REQUEST.json`, for example `{"id":"weights1","kind":"model","ref":"sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"}` or `{"id":"data1","kind":"dataset","ref":"owner/public-dataset"}`. A version in the ref or the optional `"version":"..."` pins that version. `"mode":"latest"` requires an unversioned ref: the host resolves the current Kaggle dataset/model version or HF commit, then downloads that exact version. The response records `resolved_version`; a failed lookup does not confirm old cached files as latest. Prepared ImageNet refs are fixed assets and do not take a version parameter. Read `PUBLIC_ASSET_RESPONSE.json` for the actual file path, source reference and sizes. `LATEST.json` under the asset folder tracks the last attempt and last usable snapshot; failures preserve earlier files and original timestamps. Originals remain separate from extraction under `artifacts/public-assets`. Host credentials stay host-side. Downloads share the original deadline while independent research/GPU work can continue. A failed asset does not invalidate the whole method. Push required downloaded files explicitly with a GPU request.

Keep the actual source decisions, research changes, failed attempts and best valid task artifacts. Freeze the selected candidate before the host's delivery and official scoring. A visible three-row preview or a COMPLETE status without a finite error-free public score is insufficient. Completing this baseline round precedes RSI updates; these support tools do not modify P/M/U or launch RSI.


## 已准备的离线公开权重

宿主已验证并缓存原版ImageNet ResNet34及Filament公开detector/refiner，仍通过PUBLIC_ASSET_REQUEST调用。新任务可写`{"id":"imagenet-r34","kind":"imagenet","ref":"resnet34"}`。ready后将`TORCH_HOME`设为响应中的files_directory，在程序导入库前设`HF_HUB_OFFLINE=1`；标准`smp.Unet(encoder_name="resnet34",encoder_weights="imagenet",in_channels=1,classes=1)`即可离线装入原版预训练编码器，不需要改成随机初始化。GPU请求把该资产目录列入push_paths，并用工作区相对路径设置TORCH_HOME。

Filament公开权重引用为`{"id":"filament-public-model","kind":"model","ref":"phuongncn/solar-filament-i079-weights/PyTorch/detector-refiner/1"}`，ready后得到final_detector.pt与final_refiner.pt。文件取回和小尺寸前向已验证；这不表示历史0.70已在当前评分规则下复现。缓存资产给每个任务独立副本，不能通过保存任务训练权重改写共享公开缓存。下载失败会保留HTTP状态及Retry-After；资源接口失败需要交给宿主恢复，不应据此宣布该方法无效或把强参考就绪状态改成已完成。

## Scoring environment and smoke

`control/SCORING_ENV.json` is the authoritative scoring shape for notebook units:
GPU model/count/VRAM, runtime, Internet, and model sources. Keep
`kernel-metadata.json.machine_shape` and `enable_internet` consistent with it.
Before delivery, run the minimal smoke through `GPU_REQUEST.json` and record the
measured result in workspace-root `SMOKE_RESULT.json` (`status: "passed"`,
`peak_gpu_mib`); `control/` is read-only to the researcher. The host accepts
`SMOKE_RESULT.json` in place of `control/SMOKE.json` and refuses notebook delivery
without a passed smoke when `require_smoke` is true.

## Hugging Face assets

`PUBLIC_ASSET_REQUEST` also accepts Hugging Face models:

```json
{"id": "qwen27b", "kind": "hf", "ref": "Qwen/Qwen3.8-27B@main"}
```

The host downloads through `hf-mirror.com` with `hf` and records the local files,
byte size, revision and source URL in `control/support-receipts/public_asset/`.
The original weights stay separate from any converted/quantized copy. A model
that must be used by the scored notebook also has to be published as a Kaggle
model/dataset (or already exist there) and listed in `SCORING_ENV.model_sources`;
the scoring notebook itself has no Internet.
