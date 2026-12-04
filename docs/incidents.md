# JAV 事故复盘

按时间倒序。每条：**现象 / 根因 / 修复 / 防复发**。由此沉淀的"勿改"规则在
[pitfalls.md](pitfalls.md) 与 AGENTS.md「勿改清单」。

## 2026-11-15（12-04 发现）capability_flags.json 丢失，视频与 qwen3tts 静默下线三周
- **现象**：`data/capability_flags.json` 被抹成仅剩 `{"cosyvoice.t2a": true}`；所有
  ltx25 / mh3 / qwen3tts workflow 退回 "not validated on this hardware"，公开 API 一律
  415。`/v1/health` 始终 `healthy`，约三周无人察觉；jobs 表 11-15 之后再无视频任务。
- **根因**：文件格式（indent=1）表明是服务自己的 `mark_validated` 在"读不到文件"时从
  空表写出的——文件先被删除/替换。元凶未能确认：非 pytest（conftest 隔离到
  /tmp）、非 mutagen/syncthing（同步范围不含 JAV）。更根本的设计缺陷：**验证状态的
  唯一记录是一个可被整体抹掉的 json 文件**，且 health 不反映能力缩水。
- **修复**：按 jobs 表 distinct (provider, workflow) where status='completed' 恢复 23 项
  （原文件备份 `capability_flags.json.bak-20261204`）。
- **防复发**：
  1. 验证状态改由 jobs 表 completed 记录推导，flags 只做覆盖（true 预放行 / false
     吊销），文件缺失不再等于全部未验证；
  2. `/v1/health` 新增 `status=degraded` + `degraded` 明细；
  3. `mark_validated` 写前保留 `.prev`，坏文件挪 `.corrupt-<ts>` 留证；
  4. 同期发现 10-20～11-11 的 1100+ 行改动（qwen3tts、cosyvoice 性能）只存在于 ulab
     部署目录未提交，一并补入版本库。部署目录勿长期积压未提交改动。

## 2026-10-20 qwen3tts 权重互相覆盖
- **现象**：VoiceDesign 的 model.safetensors 被 Base 的同名文件覆盖，weights.json
  条目被污染。
- **根因**：`tools/download_qwen3tts.py` 的 `--repo` 不联动 `--dest`，两个 repo 落进
  同一目录。
- **修复/防复发**：`--dest` 默认 repo 名目录、拒绝落到 models 根、registry 按目标路径写。
  恢复方法见 pitfalls §7。

## 2026-10-01 ZIT VRAM OOM（与 unichess 同卡）
- **现象**：zit t2i `CUDA out of memory`，外部进程（unichess app.py ~916MiB、selfplay
  ~1.16GiB 且增长）同卡占用。
- **根因**：VRAM 地板 256MiB 不足以覆盖外部进程在准入检查与加载之间的增长
  （TOCTOU）；`expandable_segments` 在 main() 里才 setdefault，`import torch` 已先
  发生，设置无效，白烧 640MiB 碎片。
- **修复/防复发**：`VRAM_FLOOR_MB=1536`；allocator 配置挪到 worker 顶部 import 前。
  见 pitfalls §1.3。

## 2026-10-01 profiles.yaml 整条替换导致 profile 停摆（审计发现）
- **根因**：override 整条替换内置默认，只写预算会把 `script`/`python_bin` 清空。
- **修复**：改为字段级合并 + 未知 key 报错。见 pitfalls §5。

## 2026-09-30 ZIT 内存 thrash 冻死事件循环 45 分钟
- **现象**：服务无响应 45 分钟。
- **根因**：cgroup `MemoryMax`=28G（RAM+swap 合计）低于 ZIT i2i/inpaint 的 fp32→bf16
  cast 瞬时峰值 ~29.2G，进程永久 thrash。
- **修复/防复发**：cgroup High31/Max34/SwapMax20G，profile `ram_budget_mb=30720`；
  超时路径彻底回收 worker 不复用。见 pitfalls §1.1。
