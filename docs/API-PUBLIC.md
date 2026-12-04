# JAV API 接口规范

版本 v0.1 · Base URL 由服务方提供 · 内容类型 `application/json`（上传除外）

**鉴权规则**：`Authorization: Bearer <token>`。除 `GET /v1/health` 外的**写操作**（POST/DELETE）强制校验，缺失或错误返回 `401`；`GET` 查询端点开放。Token 由服务方单独发放。

**通用约定**：
- 所有对象以 `id`（字符串，全局唯一）标识；时间戳为 UTC ISO-8601。
- 输入媒体（图/视频/音频）必须先经 `/v1/assets` 上传，任务体只引用 `asset_id`。
- 错误响应统一为 `{"detail": "<原因>"}`；批量校验为 `{"detail": {"invalid_jobs": {"<下标>": "<原因>"}}}`。

---

## 1. 任务 Jobs

### 1.1 `POST /v1/jobs` — 提交任务

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `provider` | string | 是 | `zit` \| `ltx25` \| `mh3` \| `cosyvoice` \| `qwen3tts` |
| `workflow` | string | 是 | 见 §1.2 workflow 参数表 |
| `inputs` | object | 是 | workflow 专属输入（prompt、asset_id 引用等） |
| `generation` | object | 否 | `width`/`height`/`steps`/`guidance`/`strength`/`seed`/`duration`/`fps` 等，按 workflow 取用 |
| `priority` | int | 否 | 默认 0，越大越优先 |
| `client_ref` | string | 否 | **幂等请求编号**：同一 ref 重复提交返回既有任务（`200` + `idempotent_replay:true`），不重复生成/计费；提交响应丢失后可 `GET /v1/jobs?client_ref=…` 查询是否已创建 |

响应与逻辑：
- `201` → 任务对象，`status="queued"`，附 `runtime_profile` 与 `queue_position`
- `200` → 同 `client_ref` 的既有任务（幂等重放）
- `400` 参数/资产校验失败（资产不存在、尺寸非法、**未知 inputs/generation 参数**等——参数不会被静默忽略）
- `401` 鉴权失败
- `415` workflow 当前不可用（`detail` 含原因）
- `429` 队列积压达上限（默认 500）
- **幂等缓存**：`generation.seed >= 0` 时请求是确定性的；若服务端存在**完全相同参数**（prompt/尺寸/步数/seed/引用资产一致）的已完成任务，提交将立即创建一个新任务并直接置为 `completed`，复用既有产物（新 `id`，不返回原任务 id）
- `generation.seed = -1`（默认）由服务端随机，有效 seed 不回显

任务对象：

```json
{ "id": "job_…", "provider": "…", "workflow": "…", "runtime_profile": "…",
  "status": "queued|starting_runtime|running|completed|failed|cancelled",
  "batch_id": null, "client_ref": null,
  "created_at": "…", "started_at": "…", "finished_at": null,
  "error": null, "error_type": null, "retry_count": 0, "queue_position": 3,
  "outputs": [ { "id": "out_…", "kind": "image|video|audio", "asset_id": "asset_…",
                 "url": "/v1/jobs/job_…/output?asset_id=out_…",
                 "sha256": "…", "size_bytes": 123,
                 "duration_s": 2.36, "meta": { "…": "audio 回执见 §4.7" } } ] }
```

状态机：`queued → starting_runtime → running → completed | failed | cancelled`；服务端故障重启后在途任务自动回到 `queued`。

### 1.2 Workflow 与 `inputs` / `generation` 规范

| provider.workflow | 必需 inputs | 可选 inputs | generation 关键项 |
|---|---|---|---|
| `zit.t2i` | `prompt` | `negative_prompt` | `width`/`height`/`steps`/`guidance`/`seed` |
| `zit.i2i` | `prompt`, `image` | `negative_prompt` | 同上 + `strength`（0..1 重绘幅度） |
| `zit.inpaint` | `prompt`, `image`, `mask` | `negative_prompt` | 同上；mask 白色=重绘、黑色=保留 |
| `ltx25.t2v` | `prompt` | `negative_prompt` | `width`/`height`/`duration`(s)/`fps`/`seed`/`mode` |
| `ltx25.i2v` | `prompt`, `first_image`（别名 `image`） | `negative_prompt` | 同上 |
| `ltx25.flf2v` | `prompt`, `first_image`（别名 `first_frame`）, `last_image`（别名 `last_frame`） | — | 同上 |
| `ltx25.a2v` | `prompt`, `audio` | `negative_prompt` | `fps`/`seed`/`mode`；输出时长 = `generation.duration`（默认 5s），音频裁剪到此长度（不自动跟随音频原始时长） |
| `ltx25.union_control` | `prompt`, `control_video` | `canny_low`/`canny_high`（0.01..0.99，默认 0.4/0.8） | `strength`、`shorter_size`；**不接受 duration/width/height** |
| `ltx25.motion_control` | `prompt`, `source_video` | — | 同上 |
| `ltx25.inpaint` | `source_video`, `mask_image` | `dilate_radius`（0..32，默认 5） | 同上；mask 白色=重绘，整段生效 |
| `ltx25.outpaint` | `source_video`, `canvas_width`, `canvas_height`（32 倍数，256..2048） | — | 同上；画布向外扩展 |
| `ltx25.ic_lora`（默认 reference 模式） | `reference_sheet`（参考拼版图） | `prompt` | `strength`、`shorter_size` |
| `ltx25.ic_lora`（`mode:"v2v"`） | `source_video`, `lora`∈`cinemagraph/clean_plate/ingredients/slow_motion` | `prompt` | 同上 |
| `mh3.t2v` / `i2v` / `fl2v` | `prompt`；i2v 加 `image`；fl2v 加 `first_frame`/`last_frame` | `turbo`(bool，8 步快速档) | `width`/`height`/`duration`/`fps`/`steps`/`seed` |
| `mh3.ref2v` | `prompt`, `reference_images`（1–9 张） | `turbo` | 同上 |
| `mh3.fun_control` | `prompt`, `control_video` | `control_strength`（默认 1.0，控制 canny/depth/pose/hed 风格视频） | 同上，默认 20 步 |
| `mh3.multiframe` | `prompt`, `keyframes`（`[{image|video, time}]`，≤8，`time` 秒）, `reference_images`（1–9） | `turbo` | 同上，默认 20 步 |
| `cosyvoice.t2a` | `text`（≤5000 字符，逐字朗读）, `voice_id`（`GET /v1/voices`）或 `reference_audio`+`reference_text`（内联试听） | `instruction`（表演指令，≤500 字符）, `text_frontend`（bool，默认 true）, `duration_limit_s`（时段溢出报告，见下） | `speed`（0.5–2.0，默认 1.0）/`sample_rate`（默认 48000）/`seed`（默认 42，确定性可缓存；-1 随机） |
| `qwen3tts.voice_design` | `text`（≤5000 字符，逐字朗读）, `instruct`（自然语言音色描述，≤1000 字符，**中文描述开箱支持**） | `language`（默认 `Chinese`；auto/Chinese/English/Japanese/Korean/German/French/Russian/Portuguese/Spanish/Italian，大小写不敏感）, `duration_limit_s`（时段溢出报告，见下） | `speed`（0.5–2.0，默认 1.0，atempo 后处理不变调）/`temperature`（0.1–1.5，默认 0.9）/`max_new_tokens`（256–8192，默认 2048）/`sample_rate`（默认 48000）/`seed`（默认 42；-1 随机） |
| `qwen3tts.voice_clone` | `text`（≤5000 字符，逐字朗读）, `voice_id`（`GET /v1/voices`，固定音色路线）或 `reference_audio`+`reference_text`（3 秒干声+逐字稿，内联试听，必须成对） | `instruct`（可选表演指令）, `language`（默认 `Chinese`）, `duration_limit_s` | 同 voice_design |

`cosyvoice.t2a`（配音/对白干声，CosyVoice3）：
- 输出 **WAV 单声道 PCM**，默认 48kHz；`outputs[].duration_s` 为音频实际时长（不截断台词，时长为生成结果）
- `instruction` 与 `text` 严格分离：指令只控制表演（语气/情绪/轻重音/方言，官方支持集见服务端），**永远不会被朗读**，也不会改写台词。传入含 `<|endofprompt|>` 的原文则按官方指令格式透传
- 多音字/专名发音：直接在 `text` 中内联拼音标记（如 `[j][ǐ]`），英文缩写支持原生文本归一
- 同一 `voice_id` 跨句、跨场音色一致；`reference_audio`+`reference_text` 用于正式注册前的选声试听
- `seed >= 0`（默认 42）时命中幂等缓存：相同文本+音色+指令+参数直接复用既有音频
- **参数严格校验**：`inputs`/`generation` 只接受上表列出的键；未知键一律 `400` 明确报错，绝不"接受后忽略"
- **台词严格保持**：`text` 逐字朗读，服务不改写、不增删、不重复、不漏读，不会把参考音频逐字稿或表演指令念进结果；不引入任何额外模型扩写台词或优化提示词。中文/英文/数字处理：`text_frontend=true` 时 wetext 自动归一数字/缩写（读法），`false` 时按原文送模型（CV3 自带归一化）；拼音/ARPAbet 标记与 `[breath]`/`[laughter]`/`[cough]`/`[sigh]`/`<strong>` 等官方控制标记原样透传生效
- **溢出报告**：`duration_limit_s` 设定台词时段上限；产物超限时任务仍正常完成，`meta.overflow=true` + `meta.duration_limit_s` 报告之——服务端**默认绝不截断、不自动加速**，保完整句尾
- **回执**（audio 的 `outputs[].meta`）：实际 `mode`（`zero_shot`/`instruct2`）、`instruction` 原文、`voice_id`、`seed_used`、`speed`、`text_frontend`、`sample_rate`、`duration_s`、`channels`、`peak_dbfs`、`rms_dbfs`、`clipped_samples`；另含 `sha256`/`size_bytes`（`outputs[]` 顶层）。干声输出为**单声道无损 PCM16 WAV**、无背景音乐

`qwen3tts.voice_design`（音色设计干声，Qwen3-TTS-12Hz-1.7B-VoiceDesign）：
- 音色**不**来自注册参考音频：由 `instruct` 自然语言描述直接设计（无需 `/v1/voices`、无参考录音），描述同时承担声线与表演指令（如"成年青年男声，克制、稍疲惫，普通说话"）
- 输出 **WAV 单声道 PCM16**，默认 48kHz（模型原生 24k 重采样）；`duration_s` 为实际时长（不截断台词）
- **台词严格保持**：`text` 逐字朗读，服务不改写、不增删、不重复、不漏读，不会把音色描述念进结果
- `language` 控制文本语种（默认 `Chinese`，`auto` 按文本自适应）；音色描述本身中英文均可
- **采样说明**：上游为采样解码且无 seed 钩子，`seed` 只是尽力而为——同 seed 不保证逐样本复现；相同参数的重复请求由输出缓存稳定返回首次结果（回执 `seed_used` 如实记录）
- **参数严格校验**：`inputs`/`generation` 只接受上表列出的键；未知键一律 `400` 明确报错
- **溢出报告**：`duration_limit_s` 超限时 `meta.overflow=true` + `meta.duration_limit_s`，**默认绝不截断、不自动加速**
- **回执**（audio 的 `outputs[].meta`）：`mode`="voice_design"、`instruction` 描述原文、`language`、`temperature`、`max_new_tokens`、`seed_used`、`speed`/`speed_applied`、`sample_rate`/`model_sample_rate`、`duration_s`、`channels`、`device`、`peak_dbfs`、`rms_dbfs`、`clipped_samples`；另含 `sha256`/`size_bytes`
- GPU-only 档位：GPU 被其他家族占用时任务正常排队（与 zit 同语义）
- **语速**：`speed` 0.5–2.0（默认 1.0），上游无语速参数，服务端 ffmpeg atempo 后处理实现（不变调）；回执带 `speed` 与 `speed_applied: true`

`qwen3tts.voice_clone`（固定音色干声，Qwen3-TTS-12Hz-1.7B-Base，3 秒参考克隆）：
- **解决"挑中的音色固定不下来"**：voice_design 每次都是"描述+采样"重新造音色，跨句会漂移；固定路线 = ① voice_design 跑几句候选 → ② 挑中一条产物 → ③ `POST /v1/voices` 登记 `{id, name, prompt_asset: <该产物的 asset_id>, prompt_text: <生成时用的 text>, model: "Qwen3-TTS-12Hz-1.7B-Base", kind: "designed"}` → ④ 之后所有台词用 `voice_clone` + `voice_id` 出片，音色跨句跨场景稳定（注册表版本化/409 不覆盖/试听语义同 cosyvoice 音色管理）
- 输出 **WAV 单声道 PCM16**，默认 48kHz（模型原生 24k 重采样）；`duration_s` 为实际时长（不截断台词）
- **台词严格保持**：`text` 逐字朗读，服务不改写、不增删、不重复、不漏读，不会把参考逐字稿或表演指令念进结果
- `instruct` 可选：在克隆音色上叠加表演指令（情绪/语气）；不传即参考干声的原样表达
- **采样说明**：同 voice_design——采样解码无 seed 钩子，同 seed 不保证逐样本复现；相同参数的重复请求由输出缓存稳定返回首次结果
- **参数严格校验**：只接受上表列出的键，未知键一律 `400`；voice_design 与 voice_clone 的白名单不同（如 voice_design 传 `voice_id` 会 400）
- **溢出报告**：同 voice_design；`duration_limit_s` 超限仅报告不截断
- **回执**：`mode`="voice_clone" 且带 `voice_id`；`instruction` 未传时为 null；其余字段同 voice_design

ltx25 通用扩展：`generation.mode = "fast"`（默认）| `"high"`（两段式高清，输出约 2× 分辨率，耗时更长；仅 t2v/i2v/flf2v）。
IC-LoRA 控制族（union_control/motion_control/inpaint/outpaint/ic_lora）：时长与画幅**跟随源视频/参考图**；`inputs.shorter_size` 128..768 且为 32 的倍数（默认 512）；`generation.strength` 0..1（guide 强度，默认 1.0）。

### 1.3 `POST /v1/jobs/batch` — 批量提交

```json
{ "shared": { "provider": "…", "workflow": "…", "generation": { … } },
  "jobs": [ { "inputs": { … } }, { "inputs": { … }, "generation": { … } } ],
  "client_ref": "…" }
```

- `shared` 提供各任务默认值，`jobs[]` 内字段**浅合并覆盖**（`inputs`/`generation` 同名键以 job 为准）；`client_ref` 优先级：job > shared > 批级
- **整批原子校验**：任一非法（参数/资产/workflow 不可用）→ `422 {"detail":{"invalid_jobs":{"<下标>":"<原因>"}}}`，零入队；全部合法 → `201 {"batch_id","jobs":[id…],"queue_positions":{id:n}}`
- **批量幂等**：带批级 `client_ref` 的重复提交返回既有批次 `200 {"batch_id","jobs":[id…],"counts":{…},"idempotent_replay":true}`，不重复入队/计费
- 单批上限 64；空批或超限 → `400`；加入后将超队列上限 → `429`
- 同 `runtime_profile` 任务由调度器聚组连跑；一条失败不影响批内其余（逐条独立落定状态、独立下载）

### 1.4 `GET /v1/jobs` — 任务列表

查询参数：`status`（逗号分隔多值）、`provider`、`runtime_profile`、`batch_id`、`client_ref`（按请求编号查已否创建）、`limit`（1..500）、`offset`（≥0）。
返回 `{ "total": n, "jobs": [任务对象] }`。

### 1.5 `GET /v1/jobs/{id}` — 任务详情

返回任务对象。`404` 不存在。

### 1.6 `DELETE /v1/jobs/{id}` — 取消任务

| 当前状态 | 响应 | 语义 |
|---|---|---|
| `queued` | `200 {"id","status":"cancelled"}` | 立即生效 |
| `starting_runtime` / `running` | `200 {"id","status":"cancelling"}` | 取消意图持久化，服务端在下一个检查点（提交前/结果落地前/重试前）落定 `cancelled` 并丢弃产物；**不会出现已接受取消但任务照常完成** |
| 终态 | `409` | `detail:"job already <status>"`，无法取消 |

### 1.7 `GET /v1/jobs/{id}/events` — SSE 状态流

`text/event-stream`：连接即推送当前状态 `event: status` + `data: {"status":"…"}`；此后每次状态变更再推一条，到达终态后服务端关闭；5s keepalive 注释帧；30 分钟无状态变化服务端会主动断开（重连即可，连接时重放当前状态）。

### 1.8 产物获取

- `GET /v1/jobs/{id}/outputs` → 产物数组（同任务对象 `outputs` 字段）
- `GET /v1/jobs/{id}/output?asset_id=<out_id>` → 文件字节流（`Content-Type` 按类型；内容寻址、可长期缓存与断点续传由客户端自行处理）
- 任务不存在：`404`；`asset_id` 不属于该任务：`404`

## 2. Batch

- `GET /v1/batches/{id}` → `{ "id", "counts": {"queued":n,"completed":n,…}, "jobs": [id…] }`
- `DELETE /v1/batches/{id}` → 对批内每个任务执行取消（语义同 §1.6），返回 `{ "batch_id", "result": { "<job_id>": "cancelled" | "cancelling" | "<已终态>" | "not_found" } }`；批不存在 `404`

## 3. 资产 Assets

### 3.1 上传

- `POST /v1/assets?kind=image|video|audio` — **raw body**：请求体即文件字节；可选头 `x-filename`（辅助推断 kind/扩展名）
- `POST /v1/assets/upload?kind=` — multipart，字段名 `file`
- `kind` 省略时按 `x-filename` 扩展名或 `Content-Type` MIME 推断；无法推断 → `400 "cannot infer asset kind; pass ?kind="`；空请求体 → `400`
- `201` → `{ "id": "asset_…", "type": "image|video|audio", "sha256": "…", "size": n }`
- **SHA-256 内容去重**：相同字节返回同一 `id`，重复上传不占额外空间
- 上限 2 GiB/文件（`Content-Length` 预检 + 传输中实时超限），超限 `413`

### 3.2 查询 / 删除

- `GET /v1/assets/{id}` → **直接返回文件字节流**（`Content-Type` 按 MIME、带 `Content-Disposition` 文件名）；资产不存在 `404`；记录在但底层文件缺失 `410`
- `DELETE /v1/assets/{id}` → `200 {"id","deleted":true}`；被非终态任务或已记录产物引用时 `409`（`detail` 说明引用数，不会破坏在途任务与产物可下载性）；不存在 `404`

## 4. 系统 System

### 4.1 `GET /v1/health`（无需鉴权）

`{ "status": "healthy|degraded", "degraded": [ { "workflow": "ltx25.t2v", "reason": "…" } ], "service": "JAV", "version": "…", "auth": "bearer|disabled", "state": "STOPPED|STARTING|READY|DRAINING|STOPPING", "active_profile": null|"…", "queued": n, "scheduler_running": true }`

`status=degraded`：服务存活，但有已实现且已启用的 workflow 因缺权重或未验证而不可用（明细见 `degraded`，正常时为空数组）。运维显式关闭的 runtime 不计入。

### 4.2 `GET /v1/capabilities`

按 provider 分组的实时能力表：

```json
{ "zit": { "workflows": { "t2i": { "available": true, "runtime": "zit" }, … } }, … }
```

`available=false` 时附 `reason`。提交前的可用性以本端点为准（权重、模板、硬件探测动态计算）。

`cosyvoice` 组额外附 **`model` 块**（模型名称/权重版本/原生采样率/能力清单）：

```json
{ "cosyvoice": { "workflows": { "t2a": { "available": true, "runtime": "cosyvoice" } },
  "model": { "name": "Fun-CosyVoice3-0.5B",
             "weights": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (modelscope)",
             "weights_fingerprint": "<llm.pt sha256 前 12 位>",
             "code_revision": "<CosyVoice 仓库 commit>",
             "native_sample_rate": 24000,
             "voice_cloning": "zero-shot (10-15 s reference take + verbatim transcript)",
             "features": { "instruction": true, "pinyin_hotfix": true,
                           "text_frontend": true, "mono_lossless_wav": true },
             "voice_kinds": ["local", "community", "cloud"] } } }
```

`qwen3tts` 组同样附 **`model` 块**：

```json
{ "qwen3tts": { "workflows": { "voice_design": { "available": true, "runtime": "qwen3tts" },
                               "voice_clone": { "available": true, "runtime": "qwen3tts" } },
  "model": { "name": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
             "weights": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (huggingface)",
             "weights_fingerprint": "<model.safetensors sha256 前 12 位>",
             "engine": "faster-qwen3-tts 0.5.4",
             "native_sample_rate": 24000,
             "languages": ["auto", "Chinese", "English", "Japanese", "Korean",
                           "German", "French", "Russian", "Portuguese",
                           "Spanish", "Italian"],
             "workflows": {
               "voice_design": { "checkpoint": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                 "input": "text + natural-language timbre description (instruct)",
                                 "pinning": "none — every call re-samples a fresh timbre" },
               "voice_clone": { "checkpoint": "Qwen3-TTS-12Hz-1.7B-Base",
                                "weights_fingerprint": "<Base model.safetensors sha256 前 12 位>",
                                "input": "text + 3s reference take + verbatim transcript (GET /v1/voices, or inline reference_audio+reference_text)",
                                "pinning": "register the reference once via POST /v1/voices, then reuse the voice_id across lines" } },
             "features": { "voice_design": true, "instruction_control": true,
                           "voice_clone": true, "speed_control": true,
                           "cuda_graph_accel": true, "mono_lossless_wav": true,
                           "cpu_fallback": false } } } }
```

### 4.3 `GET /v1/queue`

`{ "active_profile", "state", "queued_total", "queued_by_profile": {…}, "admission_backoff": {…} }`

### 4.4 `GET /v1/runtime`

当前模型驻留状态与资源指标（RAM/swap/VRAM）+ 最近切换事件列表。

### 4.5 `POST /v1/runtime/keepalive?ttl_s=`

刷新当前驻留模型的空闲卸载计时器（不创建任务）。返回 `{ "kept_alive": true|null, "state": "…", "idle_unload_in_s": n }`。`ttl_s` 可选，钳制到 **1..7200**（`ttl_s<=0` 或超上限都不会反向触发立即卸载）；无活跃模型时 `kept_alive=null`。

### 4.6 `POST /v1/runtime/unload`

立即释放当前驻留模型（不等空闲超时）。返回卸载前的 profile 与队列快照。有任务处于 `starting_runtime`/`running` 时返回 **409**（绝不中途打断在途任务；需先取消对应任务）。

### 4.7 角色音色库（`/v1/voices` 全套）

| 端点 | 用途 |
|---|---|
| `GET /v1/voices` | 音色列表（含 kind/role/tags/license/model/version 元数据，不含路径与逐字稿） |
| `GET /v1/voices/{id}` | 音色详情 + 版本历史 + 参考素材技术事实（时长/采样率/字节/sha256） |
| `GET /v1/voices/{id}/preview` | 参考干声试听（`audio/wav`）；未注册 404，素材缺失 410。旧别名 `/sample` 仍可用 |
| `POST /v1/voices` | 注册（201）/显式替换（200）。**默认拒绝重复注册**（409），不默默覆盖 |
| `DELETE /v1/voices/{id}` | 删除注册；历史产物不受影响，后续引用该 id 的任务提交即 400 |

列表项字段：`{ id, name, description, source, kind, role, tags, license, model, version, updated_at, revisions }`。
- `kind`：`local`（本项目授权录制）\| `community`（社区/官方示例导入）\| `cloud`（云端音色，本部署不涉及）\| `designed`（qwen3tts voice_design 产物登记的固定音色）——**兼容范围按 `model` 字段判定**
- `role`：调用方自定义的角色/用途分组标签（自由字符串），同角色多候选音色用不同 `id` + 同 `role`
- `tags`：声线描述标签（性别/年龄段/气质），供前端分组

`POST /v1/voices`（Bearer）：
`{ "id": "narrator-m", "name": "旁白男声", "prompt_asset": "<audio asset_id>", "prompt_text": "<逐字稿>", "description": "", "kind": "local", "role": "narrator", "tags": ["男声","中年"], "license": "演员书面授权（编号/日期）", "provenance": "录音来源", "model": "Fun-CosyVoice3-0.5B", "replace": false, "note": "换版原因" }`

- `prompt_asset` 必须是已上传的 `kind=audio` 资产（10–15s 单人无混响干声）；注册即时生效，无需重启，服务重启/模型运行时切换后依然可用（真相在 `config/voices.yaml`）
- **重复注册规则**：同名 `id` 且 `replace` 缺省/false → `409`（detail 给当前 version）；`replace: true` → 旧版本自动进 `history`（保留 20 版）、`version` +1、`note` 记入历史快照——绝不静默覆盖
- `model` 与本部署不符 → `422`（社区/模型专用预设导入时的兼容性校验，不入库）。本部署接受 `Fun-CosyVoice3-*`（t2a 零样本音色）与 `Qwen3-TTS-12Hz-1.7B-Base`（voice_clone 固定音色，登记 voice_design 挑中产物时用这个值）
- 也可直接编辑服务端 `config/voices.yaml` 的 `path:` 字段（盘内路径型，须在 `/mnt/data/AV` 下）；元数据键同为可选

#### 音色注册表归属

本服务是通用 TTS 服务，**不内置也不预设任何项目角色**：仓库默认注册表只含
`demo-zh-f` / `demo-zh-m` 两条官方示例素材（技术冒烟/试听占位）。具体项目的
角色音色由调用方通过 `POST /v1/voices` 在运行时注册——`GET /v1/voices` 永远是
实时唯一来源，新增/替换/删除都即时生效。运行数据文件 `config/voices.yaml`
**不入 git**（见 `.gitignore`），仓库仅保留 `config/voices.example.yaml` 说明格式。

#### 自定义音色流程

1. **准备素材**：目标角色 10–15 秒普通话**干声**（单人、无 BGM/混响、自然交谈语气，克制表达优先）＋ 与音频**完全一致**的逐字稿。素材必须来自授权演员或已获许可的音色库，`license`/`provenance` 字段记录来源与许可。
2. **上传**：`POST /v1/assets?kind=audio`（raw body 或 `/v1/assets/upload` multipart），记下返回的资产 `id`。
3. **注册**：`POST /v1/voices` 带 `{id, name, prompt_asset, prompt_text, kind, role, tags, license, provenance}`。`id` 规则 `[a-z0-9][a-z0-9_-]{0,31}`；新角色直接注册；换声用 `replace:true + note`（旧版入历史，可查 `GET /v1/voices/{id}` 回滚参考）。社区音色导入同样走资产注册（`kind: "community"`），`model` 不符会被 422 拒绝。
4. **试听验证**：`GET /v1/voices/{id}/preview` 回听参考干声；再用该 `voice_id` 跑一两句实际台词小样（建议同一句跑默认/instruct 两个变体 A/B）。
5. **未注册先试听（内联）**：跳过第 3 步，直接在任务里传 `reference_audio`+`reference_text`（成对），适合多段候选素材横向比声；不写注册表。

发音定制补充：多音字/专名在 `text` 内联拼音标记（官方语法 `[j][ǐ]`）；表演（情绪/语气/轻重音/方言）用 `instruction`；文本内还可插入 `[breath]` `[laughter]` `[cough]` `[sigh]` `<strong>…</strong>` 等官方细粒度标记——三者都不改动、也不会被朗读出台词本身。

验收工具：服务端 `tools/cosyvoice_acceptance.py --script <台词JSON文件>` 按调用方提供的台词跑「默认/带指令」A/B 矩阵，自动校验 mono PCM16/时长/非静音/无削波/哈希回执/实际模式并产出听感检查清单报告。

音色设计（qwen3tts）验收：服务端 `tools/qwen3tts_smoke.py` 跑生产形态行（含时段溢出报告、auto/英文语种切换、`speed` 语速、以及 **design → 登记 → voice_clone 固定音色全流程**），校验 48kHz mono PCM16 + 回执 meta；适合先用少量台词做音色描述 A/B（同文本换 `instruct`），挑中产物后按 §4.7 登记为固定音色再批量。


## 5. 调度与可靠性语义（调用方可依赖的行为）

- **互斥驻留**：同一时刻仅一个模型档占用 GPU；跨档切换期间新任务保持 `queued`，任何任务**不会**被中途打断
- **冷启动**：空闲卸载后首个任务需加载权重（约 +60–90s），后续同档任务连续执行
- **亲和连跑**：同档任务最多连跑 3 个即让位；他档等待 >10min 优先切换
- **准入退避**：主机内存/显存不足时任务保持 `queued` 并指数退避（15s→4min），不会因此 `failed`
- **失败重试**：`error_type` 属于运行时类（`runtime_crash` / `timeout` / `start_error` / `oom_error` / `internal_error` / `ingest_error`）时自动重入队一次（`retry_count` 递增）；参数/构图类（`compile_error`、普通 `generation_error`）直接 `failed`，不重试。ComfyUI 侧超时同样按 `timeout` 落定（触发中断+运行时重建后重试）。`error` 为人读信息（截断至 500 字符）

## 6. 状态码汇总

| 码 | 场景 |
|---|---|
| `200` | 查询/取消/回调类成功 |
| `201` | 任务、批量、资产创建成功 |
| `400` | 参数/资产校验失败（含无法推断资产类型、空上传体） |
| `401` | 缺失或错误的 Bearer token |
| `404` | 资源不存在 |
| `409` | 状态冲突（已终态取消、运行中 unload、资产被引用） |
| `410` | 资产记录存在但底层文件缺失 |
| `413` | 上传超 2 GiB |
| `415` | workflow 不可用 |
| `422` | 批量校验失败（含 `invalid_jobs` 映射） |
| `429` | 队列积压超 500 |
