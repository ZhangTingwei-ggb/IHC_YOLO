# IHC 细胞核检测与 DAB 四级分级

这是位于 `zhang/model/IHC_YOLO/` 的独立副本，源自 `IHC_Tumor_WSIPipeline/ihc_yolo/`，另支持 PathoAlign WSI 逐核 DAB 导出与补算。三个目录统一放在 `IHC_YOLO/` 下：`ihc_yolo/`（流程代码）、`ihc_pipeline/`（依赖模块 `common.py`、`wsi.py`）、`weights/pretrained/yolo11s-seg.pt`（预训练权重）。默认推理权重为 `ihc_yolo/runs/expanded_v1/weights/best.pt`。全量训练完成后的权重位于 `ihc_yolo/runs/full_v1/weights/best.pt`；使用全量权重时需显式传入 `--weights`，省略该参数仍会使用默认的 `expanded_v1` 权重。训练及测试评估完成、生成 `ihc_yolo/runs/full_v1/result.json` 后，再使用全量权重推理。示例运行结果和验证报告保存在原项目目录；推理后会在新的输出目录生成对应结果。`run.sh` 优先使用本副本或原项目的 `.venv`，最后回退到系统 `python3`。

`ihc_yolo/run.sh` 同时支持 **IHC 图块**和**整张 WSI（SVS 等 OpenSlide 格式）**。YOLO11s-seg 预测一个 `nucleus` 类，逐核还原轮廓，在 patch 和 WSI 局部视图中显示按 DAB 分级着色的分割边界，再从原始 RGB 图像测量核内 DAB 均值。训练和推理都只用 IHC。统计范围是图像里所有可评价核，包含可能的非肿瘤核。

WSI 与 patch 使用同一套权重、阈值、Mask NMS 和像素归属逻辑。单张图块和整片推理均可省略 `--weights`（此时使用默认的 `expanded_v1` 权重）。`--source` 传入 `.svs` 时会自动走 WSI 入口。

## 图块推理

在 `IHC_YOLO` 项目根目录运行。全量训练完成并生成 `ihc_yolo/runs/full_v1/weights/best.pt` 后，指定该权重推理。输出目录必须是新的空目录。

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --split test --limit 12 --evaluate \
  --output ihc_yolo/runs/full_v1_test_demo
```

也可以对单张 IHC 图块或一个图块目录推理。`--source` 接受 PNG、JPEG、TIFF，逐张处理目录第一层的图片。原训练图块为 1000 × 1000 像素，0.5 µm/像素。新图块建议使用相同尺度。单张和目录推理用 `--stain` 指定 ER、PR、Ki-67 或 unknown，输出会按染色分组。

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --source /path/to/ihc_patch.png --stain ER \
  --output ihc_yolo/runs/full_v1_patch_demo
```

对一个目录中的全部图块推理时，把单张文件路径替换成目录即可；目录中的 PNG、JPEG、TIFF 会逐张处理：

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --source /path/to/ihc_patches --stain KI67 \
  --output ihc_yolo/runs/full_v1_patches_demo
```

bash ihc_yolo/run.sh predict   \
--weights ihc_yolo/runs/full_v1/weights/best.pt   \
--source /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/yolo_test/input  \  --stain PR   --contour-width 1 \
--output /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/yolo_test/output

推理会自动保存带分割轮廓的静态 `preview.png` 和 `overlays/`。需要交互查看、缩放或按分级筛选轮廓时再运行：

```bash
bash ihc_yolo/run.sh viewer --run ihc_yolo/runs/full_v1_patch_demo
```

推理结束后，终端会显示处理的图块/细胞核数量和总耗时；同一耗时（秒）也写入 `summary.json` 的 `elapsed_seconds`。计时包含模型载入、推理和预测结果写盘；之后单独运行 `viewer` 生成交互页面的时间不计入。

### 推理参数说明

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--conf` | `0.25` | 检测置信度下限。调低会保留更多低置信度候选，可能增加误检；调高通常会减少候选，也可能漏掉弱染色或边界不清的核。 |
| `--box-iou` | `0.5` | YOLO 外接框 NMS 的重叠阈值。候选框 IoU 达到阈值时会抑制较低置信度的框；调高会减少抑制，调低会更积极地合并框重叠的候选。 |
| `--mask-iou` | `0.5` | 实例 mask 的去重阈值。预测轮廓的 mask IoU 达到阈值时保留置信度较高的核；此步骤处理轮廓重复，之后还会把不同核重叠的像素分配给离质心最近的核，等距时优先置信度较高者。 |
| `--image-size` | `1024` | YOLO 推理输入边长。调高可能保留更多细节，但推理更慢且占用更多显存；调低通常更快，但细小核的轮廓细节可能减少。 |
| `--max-det` | `8192` | 单张 patch 或单个 WSI 推理图块最多保留的候选核数。密集图块达到上限会在 `patches.csv`／`summary.json` 标记，表示该图块的检测结果可能被截断。 |
| `--contour-width` | `2` | 预览图中核轮廓线宽，单位为原图像素；只影响显示，不改变模型输出、DAB 分级或核计数。 |
| `--retina-masks` | 开启 | 将预测 mask 裁剪并还原到输入原图分辨率，便于输出精细轮廓。`--no-retina-masks` 可关闭，通常减少 mask 处理开销，但输出轮廓分辨率会降低。 |
| `--limit` | 数据集抽样 `12`；指定 `--source` 时不限 | 限制处理的图块数量。`--limit 0` 处理指定集合的全部图块；单张 `--source` 仍只处理该张图像。 |
| `--overlays` | `12` | patch 模式保存前 N 张图像的轮廓叠加图；WSI 仅在启用 `--keep-analysis` 时保存示例图。 |
| `--keep-analysis` | 关闭 | WSI 额外保存逐核 CSV、GeoJSON、逐图块 CSV 和静态复核图；默认只输出 PathoAlign 浏览所需的数据。 |
| `--evaluate` | 关闭 | 仅用于项目数据集的 `train`、`val` 或 `test` 划分，与已有伪标签轮廓及 DAB 分数匹配比较，并输出 `agreement.json` 和差异复核图；不能与外部 `--source` 或 WSI 推理一起使用。对照标签是自动伪标签，不是医生真值。 |

默认按 32 个核一批解码 mask，降低密集图块推理时的内存峰值；启用原图分辨率 mask 裁剪。推理轮廓先经过框 NMS 和 Mask IoU 去重，再给重叠区域分配唯一像素归属。

| 预测输出 | 内容 |
|---|---|
| `preview.png`、`overlays/` | 每种染色首张图块的中心区域对照、原尺寸核分割轮廓 |
| `nuclei.csv.gz` | 逐核坐标、置信度、轮廓、核像素数、DAB 均值与 `grade`（0 至 3） |
| `patches.csv` | 每图块核数、四级计数、阳性率、H-score、检测上限标记 |
| `points.html` | 交互式核轮廓查看器，由 `viewer` 命令生成 |
| `summary.json` | 按染色汇总的计数、阈值来源、跳过原因、触及上限的图块及推理耗时 `elapsed_seconds` |
| `agreement.json`、`review/` | `--evaluate` 写出的匹配统计、四级混淆矩阵和分级差异放大图 |

核 ID 在每张图块内从 0 开始。`polygon` 是图块像素坐标的 JSON 点列，外接框右下角 `x1, y1` 为开区间。阳性率为 `100 × (N1 + N2 + N3) / N`，H-score 为 `100 × (N1 + 2N2 + 3N3) / N`。按核数汇总，无可评价核时两项为 `null`。重叠图块独立计数。

## WSI 推理

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --wsi /path/to/slide.svs --stain ER \
  --output ihc_yolo/runs/full_v1_wsi_demo
```

cd /media/linjiatai/086399513677BED71/zhang/model/IHC_YOLO
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --wsi /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/yolo_test/input/wsi/2616225-3P_to_2616225-3-2.tiff \
  --mpp 0.26264 \
  --stain PR --contour-width 1 \
  --output /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/yolo_test/output/wsi/2616225-3P_to_2616225-3-2

整片推理默认生成可直接导入 PathoAlign 的 WSI 查看数据，不写 PATCH TIFF、逐核 CSV、逐图块 CSV 或静态复核图片。JPEG 多分辨率金字塔仍会生成；对很大的切片，可用 `--pyramid-quality` 调整压缩质量，用 `--pyramid-tile-size 128|256|512` 调整图块大小。

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --wsi /path/to/slide.svs --stain ER \
  --pyramid-quality 88 --pyramid-tile-size 256 \
  --output ihc_yolo/runs/full_v1_wsi_demo
```

将输出目录整体导入 `image_view` 即可打开 IHC 深度缩放视图。低倍从 `wsi_pyramid.bin` 按视口读取原图，放大后按需显示核轮廓。标题下的三个 DAB 滑块使用 `grade_thresholds` 中的 **1+、2+、3+** 下限。调节后按核内平均 DAB 重新着色并更新全片和当前视野统计；恢复原值可查看原分级。浏览时不会写回推理文件。

默认 WSI 输出包含 `image_view_wsi.json`、`wsi_pyramid.bin`、`points.bin`、`contours.bin`、`dab.bin` 和 `summary.json`。清单保持 v2，点位、轮廓及原始 0–3 分级的二进制格式不变。`dab.bin` 保存分级前的完整精度 `dab_mean_rgb2hed`，每百万个核约增加 8 MB。正常推理会自动生成，无需额外参数。

需要运行离线复核报告或 `validate_slide` 时，可加 `--keep-analysis`，额外生成 `nuclei.csv.gz`、`points.geojson`、`tiles.csv` 和静态预览。预览由已生成的金字塔构建；ROI 推理显示处理区域。该选项不会生成 PATCH TIFF。

启用 `--keep-analysis` 后，也可生成离线交互式 WSI 核轮廓查看器：

```bash
bash ihc_yolo/run.sh viewer --run ihc_yolo/runs/full_v1_wsi_demo
```

结果目录中的 `points.html` 与 `fields/` 一起保留即可查看。整片缩略总览用彩色点定位，点开局部图块后显示核分割轮廓。若 WSI 元数据没有 MPP，必须在推理命令中补充实际的 `--mpp 数值`；不要猜测该值。

如果不确定切片格式，可以直接 `--source /path/to/slide.svs`，脚本会自动识别。默认按 0.5 µm/像素、1000 像素图块和每边 64 像素上下文处理整张 WSI。可用 `--tile-size`、`--margin`、`--mpp` 调整。若只想先看一个区域，`--roi X Y 宽 高` 使用切片 level-0 像素坐标：

```bash
bash ihc_yolo/run.sh predict \
  --weights ihc_yolo/runs/full_v1/weights/best.pt \
  --wsi /path/to/slide.svs --stain ER \
  --roi 28000 13000 5700 6000 \
  --output ihc_yolo/runs/full_v1_region_demo
```

图块中心按网格划分，跨块轮廓先去重复核，再在接缝处分配共享像素。核坐标最终转换为 level-0 像素。默认读取 OpenSlide 元数据中的 MPP；缺失时必须显式提供 `--mpp`。`summary.json` 的 `whole_slide_processed` 区分整片与区域统计。

| WSI 输出 | 内容 |
|---|---|
| `image_view_wsi.json`、`wsi_pyramid.bin` | PathoAlign 的全片图像索引和按视口读取的多分辨率 JPEG 图块 |
| `points.bin`、`contours.bin` | 紧凑逐核中心/分级，以及放大后按需读取的核分割轮廓 |
| `dab.bin` | 核内平均 DAB 及各预测图块对应的核序号范围，供三阈值实时分级 |
| `summary.json` | 切片尺寸、实际范围、跨块处理、跳过原因、总计数和分阶段耗时 `timings_seconds` |
| `--keep-analysis` 生成的 CSV、GeoJSON、预览图 | 可选的逐核记录、逐图块统计和复核资料 |
| `validation.json` | 加 `--keep-analysis` 后由 `validate_slide` 生成的坐标、计数和重叠检查结论 |

默认 WSI 输出专用于 PathoAlign。`points.bin` 保存预测网格坐标，前端按核中心计数。`contours.bin` 的图块范围索引与 `origin_grid` 用于局部解码和坐标还原。PathoAlign 采用与 PATCH 一致的阴性蓝、弱阳紫、中阳橙、强阳红配色；推理生成的静态预览仍使用下表中的点颜色。

### 旧 WSI 结果补充 DAB

- v1 的 `points.geojson` 有 `properties.measurements.DAB` 时，直接将原结果连同 `image_patch_*/ihc_geo/` 导入 `image_view` 即可。
- v2 精简目录若保留了同次推理的 `points.geojson`、`summary.json` 和完整的二进制文件，也可以直接导入。生成 `dab.bin` 可省去后续导入时解析大体积 GeoJSON 的开销。
- v2 仅保留 `points.bin`、`contours.bin` 和清单时，可以用原始 WSI 重新测量已分割的核。JPEG 图像金字塔有压缩损失，无法替代原始 WSI。

在 `IHC_YOLO` 项目根目录运行下列命令之一。工具只新增 `dab.bin`，不覆盖已有文件，不需要 YOLO、权重或 GPU。完成后重新导入目录。

```bash
# 依次查找 nuclei.csv.gz、points.geojson（配合 summary.json）、summary.json 记录的原始 WSI
bash ihc_yolo/run.sh backfill_dab --run /path/to/old_wsi_run

# 原图已移动，或要明确指定用原图和保存的轮廓重新测量
bash ihc_yolo/run.sh backfill_dab --run /path/to/old_wsi_run --wsi /path/to/original.tiff
```

补算前请保留 `summary.json`，其中记录了原图尺寸、网格和 ROI。全片结果缺少汇总时也可显式指定原图；ROI 缺少原始范围时工具会停止。导入明细会核对核 ID、位置和等级；从原图复算时会检查网格、核中心和含孔洞的轮廓。所有测量值都须在原阈值下复现已保存的分级。缺少原始测量和原图时仍能按原分级浏览。

`dab.bin` 格式 `pathoalign-dab-v1`（小端）：16 字节文件头 `<8sII`（`PAWSDAB1`、核数 N、预测图块数 T），随后是按 `points.bin` 顺序的 N 个 `float64`，最后是 T+1 个 `uint32` 核序号。`prediction_tiles[i]` 的轮廓按文件内顺序使用 `[序号[i], 序号[i+1])` 的测量值；首项为 0，末项为 N，孔洞不单独占序号。

## 数据和阈值

默认 `--data` 指向 `/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/train`。`metadata/cell_manifest.csv` 包含 19,850 张 ER、PR、Ki-67 图块，划分为训练 16,164 张、验证 1,984 张、测试 1,702 张。按切片命名前缀分组，患者关系尚未核实。

对原图执行 `skimage.color.rgb2hed(rgb)[:, :, 2]`，对分配后的核内像素取均值。使用 [dab_thresholds.json](dab_thresholds.json) 中的完整精度。分数等于分界值时进入较高一级。

| 级别 | DAB 均值下限 | 点颜色 |
|---|---:|---|
| 0 阴性 | 0 | 蓝 |
| 1+ 弱 | 0.02 | 绿 |
| 2+ 中 | 0.0317977159464 | 橙 |
| 3+ 强 | 0.048373654968 | 红 |

原始标签是 Cellpose 轮廓和 0.02 阈值生成的阴阳性伪标签。两个强度分界取自 `cells_yolo/scores/train` 中 3,382,910 个阳性核的 1/3、2/3 分位数，三种染色共用。四级划分是实验设定，尚无医生复核的强度分级真值。推理时可以用 `--thresholds 0.02 0.03 0.05` 手工指定三个下限，或通过 `--threshold-file` 加载重新估算的文件。

```bash
bash ihc_yolo/run.sh calibrate --output ihc_yolo/runs/thresholds_train.json
```

## 训练

已排队的全量训练配置位于 `../configs/full_v1.json`：训练 16,164 张、验证 1,984 张、测试 1,702 张，最多训练 30 轮，从官方 `yolo11s-seg.pt` 初始化，使用 FP32、1024 输入和 batch=1。最佳权重由验证集选择，训练后自动评价完整测试集并分别统计 ER、PR、Ki-67。

OpenCode 自动任务每 1 小时运行一次 `../scripts/queue_training.py`。启动前等待现有 Cerberus 实验队列结束，并要求目标 GPU 无计算进程、显存占用不超过 2,048 MiB、利用率不超过 5%，连续两次每小时检查均为空闲后启动。`check_interval_seconds=3600` 使空闲确认记录适应小时级检查间隔；超过 90 分钟没有检查时重新确认。排队需要 OpenCode 服务运行；开始后训练以独立进程运行。检查任务在确认启动后暂停。

- 排队状态：`queue/full_v1/status.json`
- 训练日志：`queue/full_v1/train.log`（启动后生成）
- 训练结果：`runs/full_v1/`（启动后生成，最佳权重为 `weights/best.pt`）

脚本用进程身份和文件锁防止重复启动，失败时保留现场并停止自动重试。可在项目根目录手动执行一次检查：

```bash
python3 scripts/queue_training.py --config configs/full_v1.json
```

下面是另起一次小规模试训的示例：

```bash
bash ihc_yolo/run.sh train \
  --train-limit 96 --val-limit 12 --test-limit 12 --epochs 2 \
  --output ihc_yolo/runs/my_train
```

训练从 `weights/pretrained/yolo11s-seg.pt` 初始化。`cells_subset/` 软链接图像，将原始 0、1 两类标签合并为单类副本，保留多边形坐标。抽样沿用已有分组和划分，`cells_subset/selected_samples.json` 记录实际选择。各 `--*-limit` 设为 0 可使用该集合全部图块。`weights/best.pt` 由验证集选择，`result.json` 记录在测试集上的框和 mask 指标。分级推理时将 `--weights` 指向新权重即可。

## 训练与检查结果

首轮试训使用 96 / 12 / 12 抽样训练 2 轮。最初启用混合精度时第一轮验证损失出现 `NaN`。改用默认 FP32 后两轮指标均为有限值，结果见 [runs/pilot_fp32](runs/pilot_fp32/result.json)。

扩大训练使用 512 / 96 / 96 抽样训练 10 轮，结果见 [runs/expanded_v1](runs/expanded_v1/result.json)。[验证器复评](runs/expanded_v1/verify_eval.json) 的总体和三种染色指标与训练脚本保存值完全一致。单进程复评是为规避 Ultralytics 8.3 工作日志结束后多进程数据流异常退出；权重和结果文件已完整保存。

| 检查 | 首轮试训 | 扩大训练 |
|---|---:|---:|
| 检测框 mAP50 | 0.690 | 0.829 |
| 核轮廓 mAP50 | 0.607 | 0.653 |
| 96 张测试图块成功匹配 | 76,671 | 90,193 |
| 匹配核四级一致率 | 96.76% | 97.995% |
| 匹配核 F1 | 0.7349 | 0.8293 |
| 匹配弱阳性保留率 | 72.87% | 79.09% |

上述匹配按原图分辨率轮廓 IoU ≥ 0.5 一对一进行，参照的是自动伪标签，不是医生真值。完整混淆矩阵见 [comparison.json](runs/expanded_v1/comparison.json)。102,348 个检出核均有唯一像素归属和唯一位置；逐核对照数据制作脚本复算 DAB，最大绝对差为 0，详见 [overlap_check.json](runs/expanded_v1/test_points/overlap_check.json)。

### 已完成的 WSI 示例

[2617951-E.svs](runs/expanded_v1/wsi_2617951_E/summary.json) 完整切片共处理 2,021 个图块，检出 210,773 个核，其中 0 阴性 206,302、1+ 1,584、2+ 1,042、3+ 1,845 个。没有图块触及检测上限。逐点坐标和计数检查见 [validation.json](runs/expanded_v1/wsi_2617951_E/validation.json)。

[区域示例](runs/expanded_v1/er_roi_aligned/summary.json) 覆盖 16 个图块、9,440,240 个原始像素。5,993 个核的坐标、轮廓、分级和计数均通过检查，并从原始 WSI 逐核复算 DAB，最大绝对差为 0。查看器中的局部原图与整块读取逐像素一致，局部点可与 CSV 逐条对应。

以上为整张 IHC 切片上所有可评价核，不是肿瘤候选区域内的统计。没有组织过滤，也没有医生确认的肿瘤身份。当前结果不等于该切片的临床阴阳性结论。

推理时添加 `--keep-analysis` 后，才会有 `validate_slide` 所需的逐核 CSV、点位 GeoJSON 和逐图块 CSV。检查该类 WSI 输出：

```bash
bash ihc_yolo/run.sh validate_slide --run /path/to/run --recompute-dab
```

`--recompute-dab` 会重新读取原始 WSI 并逐核复算，适合最终验收；省略时只做坐标、轮廓、分级和计数的一致性检查。

生成或更新离线核轮廓查看器：

```bash
bash ihc_yolo/run.sh viewer --run /path/to/run
```
