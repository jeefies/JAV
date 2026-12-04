"""Curated public OpenAPI 3.1 contract (GET /v1/openapi.json).

Post-processes the FastAPI generator: strips /v1/internal/*, tags by
resource, annotates per-operation contract summaries (zh + x-summary-en for
bilingual doc frontends), and declares the bearer scheme on every non-GET
operation (mirrors the server middleware). Request-body schemas come from
the Pydantic models, so they cannot drift; descriptions are the
human/LLM-facing contract notes (API.md remains the authoritative prose)."""
from __future__ import annotations

INFO_DESCRIPTION = (
    "JAV 统一生成服务公开契约。任务生命周期：queued → running → completed/"
    "failed/cancelled（SSE /v1/jobs/{id}/events 可订阅）。公开字段只用 `id`；"
    "ComfyUI 细节不出 API 层。非 GET 端点需 `Authorization: Bearer`（健康/查询类 GET 公开）。"
    "provider.workflow 组合、输入槽位与参数范围以服务端 `GET /v1/capabilities` 与 "
    "API.md 为准；未在工作流中声明的输入键会被 provider 白名单拒绝（400）。\n\n"
    "Dubbing note: cosyvoice tasks may transparently execute on the CPU fallback "
    "lane while the GPU is occupied by another runtime family — the task keeps "
    "`runtime_profile: cosyvoice`; the receipt meta reports the actual device.\n\n"
    "Voice design note: qwen3tts.voice_design synthesizes speech from `text` plus a "
    "natural-language `instruct` timbre description (Chinese descriptions work "
    "out of the box) — no reference audio or voice registry needed. Each call "
    "re-samples a fresh timbre, so to PIN a voice you liked: register its output "
    "take via POST /v1/voices (prompt_asset + prompt_text) and generate further "
    "lines with qwen3tts.voice_clone + that voice_id. Sampling is stochastic "
    "upstream: identical parameter sets are made stable by the output cache, and "
    "receipts report the actual parameters."
)

TAGS = [
    {"name": "jobs", "description": "任务提交/查询/取消/产物/SSE"},
    {"name": "batches", "description": "批量任务（shared 默认 + 逐任务覆盖）"},
    {"name": "assets", "description": "素材（内容寻址 sha256，受引用保护删除）"},
    {"name": "voices", "description": "配音音色注册表（版本化，调用方自有数据）"},
    {"name": "system", "description": "能力门/运行时/队列/健康"},
]

# 每个 provider.workflow 的 inputs/generation 键清单（单一事实源）。
# 渲染进 JobSubmit schema 的 description——文档前端（含 jeefy-tools
# /docs）据此动态展示，新增 workflow 不在这里登记会让 test_openapi 漂移
# 检查失败（fail-closed，防止"靠传错参数猜字段"）。
# 约定：`*` = 必填；`(默认 x)` = 缺省值；范围/语义详见 API.md。
WORKFLOW_PARAMS: dict[str, dict[str, str]] = {
    "zit.t2i": {
        "inputs": "`prompt`*",
        "generation": "`negative_prompt`(默认 \"\")、`width`(1024)、`height`(1024)、"
                      "`steps`(9)、`guidance`(0.0)、`seed`(-1=随机)",
    },
    "zit.i2i": {
        "inputs": "`prompt`、`image`*（image asset_id）",
        "generation": "同 t2i + `strength`(0.8，(0,1])",
    },
    "zit.inpaint": {
        "inputs": "`prompt`、`image`*、`mask`*（白色=重绘/黑色=保留）",
        "generation": "同 t2i",
    },
    "ltx25.t2v": {
        "inputs": "`prompt`*、`negative_prompt`",
        "generation": "`width`(960)、`height`(544)、`duration`(5s)、`fps`(24)、"
                      "`cfg`(1.0)、`mode`(fast|high)、`seed`(-1=随机)",
    },
    "ltx25.i2v": {
        "inputs": "`prompt`、`first_image`*（别名 `image`/`first_frame`）、`negative_prompt`",
        "generation": "同 t2v + `strength`(0.7)",
    },
    "ltx25.flf2v": {
        "inputs": "`prompt`、`first_image`*（别名 `first_frame`）、`last_image`（别名 `last_frame`）",
        "generation": "同 t2v + `strength`(0.7)",
    },
    "ltx25.a2v": {
        "inputs": "`prompt`、`audio`*（audio asset_id）",
        "generation": "同 t2v（时长由 `duration` 决定，音频 trim 到该长度）",
    },
    "ltx25.ia2v": {
        "inputs": "`first_image`*（别名同 i2v）、`audio`*、`prompt`",
        "generation": "`duration`(5s)、`fps`(24)、`strength`(0.7)、`seed`（仅 fast 单段路径）",
    },
    "ltx25.bbox_control": {
        "inputs": "`bbox_project`*（`{objects:[...]}`）、`prompt`（可空）",
        "generation": "同 t2v",
    },
    "ltx25.union_control": {
        "inputs": "`prompt`*、`control_video`*、`negative_prompt`",
        "generation": "`strength`(1.0)、`cfg`(1.0)、`seed`、"
                      "`shorter_size`(512，128..768 且 32 倍数)、`canny_low`(0.4)、`canny_high`(0.8)",
    },
    "ltx25.motion_control": {
        "inputs": "`prompt`*、`source_video`*",
        "generation": "同 union_control（无 canny 键）",
    },
    "ltx25.inpaint": {
        "inputs": "`source_video`*、`mask_image`*（白色=重绘）、`prompt`（可空）",
        "generation": "同 union_control + `dilate_radius`(5，0..32)",
    },
    "ltx25.outpaint": {
        "inputs": "`source_video`*、`canvas_width`*、`canvas_height`*（32 倍数 256..2048）",
        "generation": "同 union_control",
    },
    "ltx25.ic_lora": {
        "inputs": "reference 模式：`reference_sheet`*；`mode`(reference|v2v)；"
                  "v2v 模式：`source_video`* + `lora`(cinemagraph|clean_plate|ingredients|slow_motion)",
        "generation": "同 union_control",
    },
    "mh3.t2v": {
        "inputs": "`prompt`*、`negative_prompt`",
        "generation": "`width`(768)、`height`(416)、`duration`(5s)、`fps`(24)、"
                      "`steps`(20)、`seed`(-1=随机)",
    },
    "mh3.i2v": {
        "inputs": "`prompt`、`first_frame`*（别名 `image`）",
        "generation": "同 t2v + `strength`(0.7)",
    },
    "mh3.fl2v": {
        "inputs": "`prompt`、`first_frame`*、`last_frame`*",
        "generation": "同 t2v + `strength`(0.7)",
    },
    "mh3.ref2v": {
        "inputs": "`prompt`、`reference_images`*（1-9 张 image asset_id）",
        "generation": "同 t2v",
    },
    "mh3.fun_control": {
        "inputs": "`prompt`*、`control_video`*（video asset_id）、`control_strength`(1.0)",
        "generation": "同 t2v（steps 默认 20）",
    },
    "mh3.multiframe": {
        "inputs": "`prompt`、`reference_images`*（1-9）、`keyframes`*"
                  "（`[{image|video, time}]`，≤8，time 单位秒）",
        "generation": "同 t2v",
    },
    "cosyvoice.t2a": {
        "inputs": "`text`*（逐字朗读，≤5000 字符）、`voice_id`（二选一：`GET /v1/voices` 注册表）"
                  "或 `reference_audio`+`reference_text`（内联试听，必须成对）、"
                  "`instruction`（表演指令 ≤500 字符）、`text_frontend`(true)、`duration_limit_s`",
        "generation": "`speed`(1.0，0.5..2.0)、`seed`(42，-1=随机)、`sample_rate`(48000)",
    },
    "qwen3tts.voice_design": {
        "inputs": "`text`*（逐字朗读，≤5000 字符）、`instruct`*（自然语言音色描述，≤1000 字符，"
                  "中文描述开箱支持）、`language`(Chinese，auto+10 语种大小写不敏感)、`duration_limit_s`",
        "generation": "`speed`(1.0，0.5..2.0，atempo 后处理)、`temperature`(0.9，0.1..1.5)、"
                      "`max_new_tokens`(2048，256..8192)、`seed`(42，-1=随机)、`sample_rate`(48000)",
    },
    "qwen3tts.voice_clone": {
        "inputs": "`text`*、`voice_id`（二选一：`GET /v1/voices` 注册表，固定音色路线）"
                  "或 `reference_audio`+`reference_text`（内联试听，必须成对）、"
                  "`instruct`（可选表演指令）、`language`(Chinese)、`duration_limit_s`",
        "generation": "同 voice_design",
    },
}


def _params_doc(field: str) -> str:
    lines = [f"按 `provider.workflow` 列出的 `{field}` 键（`*`=必填；"
             f"未列出的键一律 400 拒绝，不会被静默忽略；范围与语义详见 API.md）：", ""]
    for key, params in WORKFLOW_PARAMS.items():
        lines.append(f"- **{key}**：{params[field]}")
    return "\n".join(lines)

# (method, path) -> (summary_zh, summary_en, description-or-None)
OVERLAY: dict[tuple[str, str], tuple[str, str, str | None]] = {
    ("post", "/v1/jobs"): (
        "提交单个任务", "Submit a job",
        "201 返回 job；同 `client_ref` 重放返回 200 + `idempotent_replay:true`。"
        "队列深度超限 429；provider/workflow 未过能力门 400/422。"),
    ("post", "/v1/jobs/batch"): (
        "提交批量任务", "Submit a batch",
        "`shared` 提供 provider/workflow/priority/client_ref 与 inputs/generation 的"
        "共享默认，`jobs[]` 逐条覆盖；batch 级 client_ref 同样幂等重放。"),
    ("get", "/v1/jobs"): (
        "列出任务", "List jobs",
        "过滤：status/runtime_profile/batch_id/provider/client_ref；limit≤500。"
        "queued 项带队列位置。"),
    ("get", "/v1/jobs/{job_id}"): (
        "查询单个任务", "Get a job",
        "公开字段：id/provider/workflow/status/runtime_profile/inputs 回执/generation/"
        "outputs[]（含 meta：sha256、duration_s、device 等）/client_ref/时间戳。"),
    ("delete", "/v1/jobs/{job_id}"): (
        "取消任务", "Cancel a job",
        "queued 立即 cancelled；running 置持久化 cancel_requested，由调度器在检查点"
        "落定（返回 cancelling）。已是终态 409。"),
    ("get", "/v1/jobs/{job_id}/outputs"): ("产物列表", "List outputs", None),
    ("get", "/v1/jobs/{job_id}/output"): (
        "下载产物", "Download an output file",
        "按 role/kind 选择文件（配音 WAV、视频 mp4 等）。"),
    ("get", "/v1/jobs/{job_id}/events"): (
        "SSE 事件流", "SSE event stream",
        "`text/event-stream`：任务状态变更逐条推送，终态后服务端关闭。"),
    ("get", "/v1/batches/{batch_id}"): (
        "查询批次", "Get a batch",
        "聚合进度 + 子任务列表。"),
    ("delete", "/v1/batches/{batch_id}"): (
        "取消批次", "Cancel a batch",
        "对全部非终态子任务执行与单任务取消相同的语义。"),
    ("post", "/v1/assets"): (
        "上传素材（raw body）", "Upload an asset (raw body)",
        "内容寻址（sha256 去重）。kind 由 `?kind=` 或 Content-Type/x-filename 推断，"
        "无法推断 400。"),
    ("post", "/v1/assets/upload"): (
        "上传素材（multipart）", "Upload an asset (multipart)",
        "同 POST /v1/assets，form 字段 `file`。"),
    ("get", "/v1/assets/{asset_id}"): ("素材元数据", "Asset metadata", None),
    ("delete", "/v1/assets/{asset_id}"): (
        "删除素材", "Delete an asset",
        "被任何 job/batch 引用时拒绝（409，引用保护）。"),
    ("get", "/v1/voices"): (
        "音色列表", "List voices",
        "调用方自有数据：注册表内容不属于公开文档；含 kind/license/role/version。"),
    ("post", "/v1/voices"): (
        "注册音色", "Register a voice",
        "重复 voice_id 默认 409；`replace:true` 覆盖且旧版进 history（version+1）。"
        "素材必须是已上传托管音频 + 逐字 transcript（zero-shot 参考 10-15 s）。"),
    ("get", "/v1/voices/{voice_id}"): ("音色详情", "Voice detail", None),
    ("delete", "/v1/voices/{voice_id}"): ("删除音色", "Delete a voice", None),
    ("get", "/v1/voices/{voice_id}/preview"): (
        "试听 WAV", "Preview WAV",
        "确定性短样本（canonical 路径；/sample 为兼容别名）。"),
    ("get", "/v1/voices/{voice_id}/sample"): (
        "试听 WAV（兼容别名）", "Preview WAV (compat alias)", None),
    ("get", "/v1/capabilities"): (
        "能力门", "Capability gates",
        "available = 模板已实现 + runtime 启用 + 权重在盘 + 已在实机验证。"
        "附 cosyvoice / qwen3tts 模型信息块。"),
    ("get", "/v1/runtime"): (
        "运行时观测", "Runtime observability",
        "双通道（GPU lane + CPU lane）状态、PID、RSS、空闲卸载计时。"),
    ("post", "/v1/runtime/keepalive"): (
        "保持驻留", "Keep runtime warm",
        "阻止指定 profile 的空闲卸载窗口。"),
    ("post", "/v1/runtime/unload"): (
        "手动卸载", "Unload runtime now",
        "立即释放 runtime（无在途任务时）。"),
    ("get", "/v1/queue"): (
        "队列快照", "Queue snapshot",
        "active_profile/state + `cpu_*` 兜底通道观测 + 各 profile 排队深度。"),
    ("get", "/v1/health"): (
        "健康检查", "Liveness",
        "liveness + 调度器/状态机概况。公开 GET。`status` 为 `healthy` 或 "
        "`degraded`：后者表示有已实现且已启用的 workflow 因缺权重/未验证而不可用，"
        "明细见 `degraded: [{workflow, reason}]`（进程仍存活、可接其余任务）。"),
    ("get", "/v1/openapi.json"): (
        "本契约文档", "This contract",
        "OpenAPI 3.1 JSON（公开面，已剔除 internal 端点），供文档前端动态渲染。"),
}


def _tag_of(path: str) -> str:
    seg = path.strip("/").split("/")
    if len(seg) < 2:
        return "system"
    if seg[1].startswith("jobs"):
        # /v1/jobs/batch belongs to batches
        return "batches" if seg[1] == "jobs" and len(seg) > 2 and seg[2] == "batch" else "jobs"
    if seg[1].startswith("batches"):
        return "batches"
    if seg[1].startswith("assets"):
        return "assets"
    if seg[1].startswith("voices"):
        return "voices"
    return "system"


def curate(spec: dict) -> dict:
    """In-place: internal strip + tags/summary/description/security/scheme."""
    paths: dict = spec.get("paths", {})
    for p in [k for k in paths if k.startswith("/v1/internal")]:
        del paths[p]
    for p, item in paths.items():
        for method, op in item.items():
            if method not in ("get", "post", "delete", "put", "patch"):
                continue
            op["tags"] = [_tag_of(p)]
            summary, summary_en, desc = OVERLAY.get((method, p), ("", "", None))
            if summary:
                op["summary"] = summary   # curated text wins over the generated "Create Job" form
            if summary_en:
                op["x-summary-en"] = summary_en  # bilingual renderer in doc frontends
            if desc:
                op["description"] = desc
            if method != "get":
                op["security"] = [{"BearerAuth": []}]
    spec["tags"] = TAGS
    # 参数清单注入 JobSubmit schema：文档前端直接从契约渲染 inputs/generation
    # 字段表（调用方不必靠传错参数从 400 报错里反推）
    schemas = spec.setdefault("components", {}).setdefault("schemas", {})
    job_submit = schemas.get("JobSubmit")
    if job_submit:
        props = job_submit.setdefault("properties", {})
        if "inputs" in props:
            props["inputs"]["description"] = _params_doc("inputs")
        if "generation" in props:
            props["generation"]["description"] = _params_doc("generation")
    comps = spec.setdefault("components", {})
    comps.setdefault("securitySchemes", {})["BearerAuth"] = {
        "type": "http", "scheme": "bearer",
        "description": "JAV_API_TOKEN（操作员在部署侧下发；GET 查询面不要求）"}
    info = spec.setdefault("info", {})
    info.setdefault("description", INFO_DESCRIPTION)
    info.setdefault("contact", {"name": "JAV", "url": "https://tools.jeefy.top/docs"})
    spec.setdefault("servers", [{"url": "/", "description": "same origin"}])
    return spec


def cached_spec(app) -> dict:
    """Generate once per process; FastAPI already caches app.openapi_schema,
    but curate() must run exactly once (it mutates in place)."""
    if getattr(app, "_jav_openapi_spec", None) is None:
        app._jav_openapi_spec = curate(app.openapi())
    return app._jav_openapi_spec
