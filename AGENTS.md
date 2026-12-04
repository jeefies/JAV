# JAV — AI 编码代理须知

本目录是 JAV 统一生成服务。自然语言注释以中文为主的约定沿用 AV workspace。

## 必读上下文
- 架构设计（决策依据，先读再改）：`/mnt/data/AV/JAV-DESIGN.md`
- API 契约：`API.md`；架构原始思路：`/mnt/data/AV/struct.md`
- 坑与背景细节：[`docs/pitfalls.md`](docs/pitfalls.md)；事故复盘：[`docs/incidents.md`](docs/incidents.md)

## 关键不变式（改代码前确认）
1. **同一时刻最多一个 runtime 进程占用 GPU 大权重**。RuntimeSupervisor 的
   asyncio.Lock 是唯一入口；不要绕过它 spawn 任何推理进程。
   `tools/first_validation.py` 与在线服务互斥（health 探测 + lockfile），不要绕过。
   唯一例外是 **CPU 兜底通道**（`Profile.gpu=False`，如 `cosyvoice-cpu`）：
   supervisor 内第二槽位，与 GPU 并行，不占显存、仍过 RAM 准入、仍经 supervisor
   spawn（细节 pitfalls §4）。
2. **绝不中途杀死 running 任务来切换 runtime**（用户显式 cancel 除外）。
   取消是持久化 `cancel_requested` 标志 + 调度器检查点落定，勿改回内存态。
3. **RAM 准入**：启动任何 backend 前必须过 `check_admission`
   （MemAvailable+SwapFree 与 VRAM free 双检查）。本机 30G RAM 与 unichess
   训练共存，admission 是 OOM 防线，禁止调低 `JAV_MEM_FLOOR_MB`；
   VRAM 探针失败是 **fail-closed**（`JAV_VRAM_GATE=off` 仅限排障）。
4. **权重只能在 /mnt/data/AV**（用户红线）。新增权重放
   `ComfyUI/models/<分类>/`；diffusers 缓存固定 `HF_HOME=/mnt/data/AV/JAV/data/hf_home`。
   验收前跑 `python3 tools/audit_weights.py`。
5. 公开 API 字段只用 `id`；ComfyUI 细节（prompt_id、节点图）不得泄漏到 API 层，
   workflow 变更只改 `jav/workflows/*` 模板与 manifest。
6. jeefy-tools 兼容层**故意不存在**；外部适配是独立后置任务。
7. **安全边界**：`/v1/internal/*` 只认 `X-JAV-Callback` 秘密头，且回调路径必须
   落在托管目录白名单内（防伪造回调读取任意文件）。**Bearer 已启用（2026-10-01）**：
   `JAV_API_TOKEN` 在 `~/.config/jav/env`（600，仓库外）经 drop-in 注入，非 GET 端点
   强制校验；**token 值严禁写入 git 跟踪文件**。资产删除受引用保护。
8. **能力门的真相是 jobs 表**：有 completed 记录 = 已在本机验证；
   `capability_flags.json` 只做覆盖（true 预放行 / false 吊销）。health 能力缩水必须
   报 `degraded`（incidents 2026-11-15）。

## 开发
- 解释器：统一 conda env `comfyui`（服务、ZIT/qwen3tts worker、ComfyUI backend 同一
  `/home/jeefy/miniconda3/envs/comfyui/bin/python3`）。**例外：cosyvoice worker 用独立
  venv `/mnt/data/AV/venvs/cosyvoice`**（pitfalls §6.1）。comfyui env 里
  **transformers 钉 5.15.1、huggingface_hub 钉 1.27.0**，改前先跑 LTX gemma_encoder
  导入检查（pitfalls §7）。
- 测试：`python3 -m pytest tests -q`（FakeBackend 驱动，秒级，不占 GPU/内存；沙箱在
  `<tmp>/kilo/jav-test`，可用 `JAV_TEST_ROOT` 覆盖）。GPU 级验收：
  `tools/live_e2e.py`（zit/ltx25/mh3，校验产物内容）、`tools/cosyvoice_smoke.py`、
  `tools/qwen3tts_smoke.py`；**跑前确认 GPU 没有别的训练在用**。
- 修改 profile 预算：`jav/config.py`（默认值）或 `config/profiles.yaml`（**字段级
  合并**覆盖，pitfalls §5）。
- 服务：`systemctl --user {start|restart|status} JAV.service`；
  unit 在 `deploy/JAV.service`，编辑后 `cp` 到 `~/.config/systemd/user/` 并
  `daemon-reload`。cgroup 内存上限（High31/Max34/SwapMax20G）与 profile 预算需一起权衡。
- 停机预算：优雅停机最坏路径 = 调度器等待在途(90) + comfy `/free`(10) + terminate(15)
  + supervisor VRAM 确认(30) ≈ 145s，必须 < `TimeoutStopSec`（现为 **180**）。改任一
  数字都要同步改另一处，否则 systemd 会 SIGKILL CUDA 子进程留下"幽灵显存"。
- **部署目录（ulab `/mnt/data/AV/JAV`）不要长期积压未提交改动**：改完即提交推送
  （incidents 2026-11-15 曾有 1100+ 行只存在于工作区六周）。

## 勿改清单（一行一条，详情见链接）
- ZIT RAM 峰值 ~29.2G，cgroup Max 不得低于它；超时必须回收 worker 不复用 — pitfalls §1.1
- 幽灵显存导致的准入退避是预期行为，不加重试 — §1.2
- `VRAM_FLOOR_MB=1536` 不下调；`expandable_segments` 必须在 `import torch` 之前 — §1.3
- selfplay 活跃期 zit 准入退避排队是预期，勿改成放行 — §1.3
- DynamicCombo 用点号键，不写嵌套 dict — §2
- `seed=-1` 由 `eff_seed` 编译期随机化，不进图 — §2
- 音频 latent `frame_rate` 由 manifest `audio_fps` 绑定，不硬编码 — §2
- GPU 子进程 env 剥离 `JAV_API_TOKEN`（ComfyUI 另剥 callback secret）— §3
- `_finish` 是取消竞态唯一闸口；callback 路径消费者先过 `_contained` — §3
- GPU 空闲时走 GPU 快通道，勿改成"总是先抢 CPU" — §4
- 调度器按 id `claim_job` 认领，勿改回 `claim_next`+比对 — §4
- 验证状态勿改回单靠 flags 文件；health 勿改回恒定 healthy — §4
- profiles.yaml 字段级合并，勿改回整条替换 — §5
- cosyvoice venv 必须 torch 2.7.1+cu128（sm_120）— §6.1
- 有 instruction 时走 instruct2 逐句 prompt_wav，勿统一走 spk 注册 — §6.2
- VoiceCache 键含参考文件 (mtime,size)+逐字稿，勿改回按 voice_id 一次性注册 — §6.2
- t2a/qwen3tts 参数白名单：未知键 400，不接受后忽略 — §6.3
- qwen3tts worker 强制 HF 离线，缺权重 fail-closed，不回源下载 — §7
- qwen3tts 下载脚本每个 repo 落独立目录；勿手改 weights.json — §7
