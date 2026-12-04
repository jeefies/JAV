# JAV 已知坑与背景细节

AGENTS.md「勿改清单」每一条的完整背景。按主题组织；事故经过见
[incidents.md](incidents.md)。新增条目：写清**现象 → 原因 → 正确做法 → 勿改成什么**。

## 1. 内存与显存

### 1.1 ZIT worker RAM 峰值与 cgroup 上限
ZIT worker **实测峰值 ~29.2G RSS**（i2i/inpaint 的 fp32→bf16 derived cast 瞬间；
常驻 bf16 ~20G + fp32 副本）。cgroup `MemoryMax` 是 RAM+swap 总和，若低于该峰值会
**永久 thrash 且冻死事件循环**（见 incidents 2026-09-30）；profile
`ram_budget_mb=30720` 与 High31/Max34 需同步权衡。超时重试路径必须彻底回收旧 worker
（scheduler 已在 job_timeout 时 `sup.shutdown("job_timeout")`，勿改回复用）。

ZIT derived pipeline（i2i/inpaint）首次使用需 fp32→bf16 全量 cast，首任务比 t2i
慢数分钟，属正常。

### 1.2 幽灵显存
SIGKILL CUDA 进程会留下驱动级"幽灵"VRAM 占用；vram 准入会让后续任务排队退避直至
释放，属预期行为，不要为此加重试逻辑。这也是停机预算必须 < `TimeoutStopSec` 的原因。

### 1.3 与 unichess 同卡共存
unichess 的 `app.py`（~916MiB 常驻）与 `Kit selfplay`（~1.16GiB，会增长）都占用
GPU 0，不在 JAV 互斥锁管辖内。ZIT worker 真实 VRAM 峰值 ~13.4GiB（budget 12800 偏乐观）。

防线：
- `VRAM_FLOOR_MB=1536`（自 256 上调，覆盖外部共存的 TOCTOU 增长窗口）；
- `expandable_segments`：**必须在 `import torch` 之前设置**（zit_worker 顶部；
  main() 里 setdefault 无效，曾因此白烧 640MiB 碎片）。ComfyUI backend 同策略。

selfplay 活跃期 zit 准入会持续退避排队（预期行为，勿"优化"成放行）；显存侧与 RAM
侧同理：**预算 = 实测峰值，地板 = 外部增长余量**。

## 2. ComfyUI 工作流图

- **v3 io 节点的 DynamicCombo**（如 ResizeImageMaskNode 的 resize_type）在 API
  prompt 里的合法形态是 `"resize_type": "<选项字符串>"` + `"resize_type.<子字段>": value`
  点号键；写成嵌套 dict 会通过验证但在 execute 时丢参（`comfy_provider._set_deep`
  已自动展开，模板初值保持点号形态）。
- RandomNoise 等采样节点要求 seed ≥ 0：`seed=-1`（随机）由 `models.eff_seed` 在编译期
  随机化，勿把 -1 直接注入图。
- 音频 latent 的 `frame_rate` 必须由 manifest `audio_fps` 绑定 `gen["fps"]`
  （t2v/i2v/flf2v/bbox 及 upscale 变体，2026-10-01 已统一）；模板字面量只是初值，
  勿改回硬编码（flf2v 曾冻结在 24、其余 25，造成 A/V 映射跨 workflow 漂移）。

## 3. 安全

- GPU 子进程环境必须剥离 `JAV_API_TOKEN`（第三方 ComfyUI 节点可执行任意代码；
  ComfyUI 还额外剥 `JAV_CALLBACK_SECRET`）。ZIT worker 保留 callback 三件套但同样
  不见 token。新增 backend spawn 时照抄该 scrub。
- 调度器 `_finish` 是取消竞态的最后闸口（completed + cancel_requested → 落定
  cancelled），勿在别处绕过它直接 `set_status("completed")`。取消路径的 `Path.unlink`
  与 `_ingest_outputs` 共用 `_managed_roots`/`_contained` 白名单，任何新增 callback
  路径消费者都必须先过 containment。

## 4. 调度与能力门

- **CPU 兜底通道（2026-10-06）**：`Profile.gpu=False` 的 profile（`cosyvoice-cpu`）走
  supervisor 内部第二槽位（`_cpu_lock`/`cpu_backend`），与 GPU 通道**并行**；它必须
  完全不占 NVIDIA 显存、跳过 VRAM 门、仍过 RAM 准入，且所有 spawn 依旧经 supervisor。
  worker 回调带 `lane` 标签（cosyvoice_worker 的 CV_LANE，supervisor._route 路由），
  runtime.state 按 lane 分文件（`runtime.state` / `runtime.state.cpu`）。GPU 空闲时
  主循环仍走 GPU 快通道（`_cpu_target` 只在 GPU 被其他家族占用或 cosyvoice 准入退避时
  接管），勿改成"总是先抢 CPU"。
- **任务认领按 id**（2026-12-04）：调度器在 Python 里挑选，再 `store.claim_job(id)`
  做 compare-and-set。旧路径"按 profile `claim_next` 再比对 id、不一致放回"在同
  priority 同 created_at 平局时可能同步空转（无 await，冻住事件循环）。`claim_next`
  仅保留给测试/工具，调度器勿改回。
- **验证状态真相 = jobs 表**（2026-12-04）：某 `provider.workflow` 在 jobs 表有
  `completed` 记录即视为已在本机验证；`data/capability_flags.json` 只做运维覆盖：
  `true` = 预放行（首次验证 smoke 用），`false` = 吊销（优先级最高，reason
  `revoked by operator`）。文件缺失 = 无覆盖，**不等于**全部未验证。
  `/v1/health` 在已实现+已启用的 workflow 因缺权重/未验证而不可用时返回
  `status=degraded` 并列出明细（disabled/revoked 不计）。勿把 health 改回恒定
  healthy，勿把验证状态改回单靠 flags 文件（见 incidents 2026-11-15）。

## 5. 配置

- **profiles.yaml 是字段级合并**（2026-10-01 审计修正）：override 只替换它写出的 key，
  其余继承内置默认；未知 key 直接报错。旧版是整条替换，只写预算会把
  `script`/`python_bin` 清成空串导致该 profile 全量停摆，勿改回。

## 6. CosyVoice（t2a）

### 6.1 依赖隔离（2026-10-04 t2a 上线）
本机是 RTX 5070 Ti（**sm_120**），上游 requirements 钉的 torch 2.3.1+cu121 最高只到
sm_90，装上只会 CUDA 报错——venv（`/mnt/data/AV/venvs/cosyvoice`）内必须
`torch==2.7.1+cu128`（torchaudio 同步）。conda 默认 channels 走 tuna 镜像已 403，建环境
用 `uv venv --seed` + pip 走 `mirrors.aliyun.com`；openai-whisper 需
`--no-build-isolation`（其 setup.py 要 pkg_resources，build 隔离环境的 setuptools≥81
已删除）。推理链真实需要：whisper/onnxruntime/hyperpyyaml/wetext/**lightning**
（matcha.utils）/**gdown+wget**（matcha utils）/**x-transformers**（CV3 flow DiT）/
**pyarrow+pyworld**（cosyvoice3.yaml 引用的 dataset.processor）。缺任何一个表现为
AutoModel 加载期 pydoc locate ImportError。

### 6.2 instruct2 与注册 spk 互斥
`frontend_instruct2` 传了 `zero_shot_spk_id` 会直接加载 spk2info 并**丢弃 instruct
文本**（逐句表演指令会静默失效）。cosyvoice_worker 的实现是正确的：有 instruction →
逐句传 prompt_wav 的 instruct2（无 spk 捷径）；无 instruction → add_zero_shot_spk
注册后的快速路径。勿"优化"成统一走 spk 注册。spk2info.pt 是只读快照（模型目录不回写），
音色真相在 `config/voices.yaml`，worker 进程启动后按任务懒注册。VoiceCache 的缓存键含
参考文件 (mtime,size)+逐字稿：`POST /v1/voices replace=true` 换素材后 worker 不死也会
自动重提特征，勿改回"按 voice_id 一次性注册"（陈旧 embedding）。

### 6.3 音色管理语义（2026-10-05）
重复注册默认 **409**，显式 `replace:true` 才覆盖（旧版进 history，version+1，保留
20 版）；`kind/license/provenance/role/tags` 为来源/许可元数据；`model` 不符部署名 422。
试听端点正名 `/preview`（`/sample` 是兼容别名）。t2a inputs/generation **白名单**：
未知键 400（"不支持的参数明确报错，不能接受后忽略"）。`client_ref` 是幂等请求编号：
POST /v1/jobs(/batch) 同 ref 重放既有任务/批次（200 + idempotent_replay），
tools/cosyvoice_smoke.py 每 case 用独立 ref，重跑会命中重放（200 也是成功）。

### 6.4 实测数据
加载 17s，VRAM 峰值 3.9G / RSS 7.3G（budget 6144/12288 有余量，仍属小档）；RTF
0.2–0.7。**CPU 兜底通道实测（2026-10-06，MH3 批量并发下）**：加载 10s、8 线程峰值
RSS 8.7G、RTF≈2.0（instruct2 与 zero_shot 相当）→ profile 预算 ram 10240 /
idle_unload 120s。CPU/GPU 同 seed 数值结果本就不同，任务回执 meta.device 如实记录执行
设备；runtime_profile 契约不变（仍显示 "cosyvoice"，路由是实现细节）。t2a 默认
seed=42（确定性 → §7 缓存复用）；输出 24k 模型采样率 → 重采样到
`generation.sample_rate`（默认 48k）mono PCM16。wetext FST 自动缓存于
~/.cache/modelscope/hub/pengzhendong（只含 .fst，不触发 audit_weights 红线；缺失时
官方降级为无前端，CV3 自带文本归一化，无碍）。

## 7. Qwen3-TTS（voice_design / voice_clone，2026-10-20 上线）

- provider `qwen3tts` / workflow `voice_design`（描述造音）与 `voice_clone`（3 秒参考
  克隆=**固定音色**）/ profile `qwen3tts`（GPU-only，无 CPU 兜底槽）。两个 workflow
  共用 profile，worker 内双 checkpoint **互斥换装**（同时刻一个驻留，切换 1-3s，VRAM
  峰值不变）；`weights_missing` 是新 error_type（不重试）。
- **固定音色路线**（回应"挑中的音色固定不下来"）：voice_design 每次都是"描述+采样"
  重新造音色会漂移 → 挑中产物后 `POST /v1/voices` `{prompt_asset: <产物 asset_id>,
  prompt_text: <生成时 text>, model: "Qwen3-TTS-12Hz-1.7B-Base", kind: "designed"}`
  登记 → 之后 `voice_clone` + `voice_id` 跨句稳定。voices.py 的 `_KINDS` 已加
  `designed`；system.py 的 model 校验接受 `Fun*` 与 `Qwen3-TTS-12Hz-1.7B-Base` 两个部署名。
- **speed 语速**（两个 workflow 都有，0.5-2.0 默认 1.0）：上游 generate_* 无语速参数，
  worker 用 **ffmpeg atempo** 后处理（不变调），回执 `speed`+`speed_applied`；溢出判定
  用伸缩后时长（诚实回执）。
- **权重下载**：`tools/download_qwen3tts.py` 每个 repo 落自己的目录（见 incidents
  2026-10-20）。**恢复方法**：对两个 repo 各跑一次下载脚本（sha 不符自动重下并修复
  registry），勿手改 weights.json。
- 实测：加载 2.5s（换装热加载 0.6s），VoiceDesign 峰值 reserved 4.4G、Base clone
  驻留 4.8G → budget 6144；RTF 0.27–0.42，RSS 2.9G（budget 8192）。
- worker env 强制 `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` + `HF_HOME` 指到
  data/hf_home：权重只准读本地盘，缺失即 fail-closed（`weights_missing`），不静默回源
  下载（回源会落到 /mnt/data/AV 之外，违反红线）。
- **环境**：worker 不用独立 venv，就用统一 comfyui env。faster-qwen3-tts 的依赖
  qwen-tts-hf 硬钉 `transformers>=5.15.1,<6`，而 comfyui env 原生带 transformers 5 +
  torch 2.11+cu130（sm_120 graph 捕获实测正常），装它比隔离 venv 更省且不冲突。
  **transformers 钉在 5.15.1**（作者验证组合；5.20.1 未验证且 ROCm 侧报过 MimiConfig
  rope_theta），`huggingface_hub` 保持 1.27.0 不动（diffusers 要 <2.0）。**改这两个
  版本前先跑 LTX gemma_encoder 内部 API 导入检查**（`modeling_rope_utils`/
  `modeling_auto`）。安装附带 gradio/librosa/sox/onnxruntime 等（qwen-tts-hf 依赖树），
  未动 fastapi/diffusers/torch 主版本。
- 启动时 stderr 有 `sox: not found` 警告（librosa 导入探测），无害。
