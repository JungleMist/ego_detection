# 离线 WBF 聚合

`src/ego_detection/ensemble.py` 接受各模型的 COCO 像素 xywh 预测，在逐图归一化 xyxy 坐标中进行类别内 WBF 或 NMS，再转换回像素 xywh。模型权重必须为有限正数，`max_det` 是跨类别的每图总上限。零分框会被过滤，`skip_box_thr=0` 仍可使用；输出坐标必须有限且宽高为正。

## 来源和推理记录

搜索入口为 `scripts/explore_model_ensemble.py`，配置示例为 `configs/experiments/ensemble/existing_models.json`。每个来源目录需要 `parameters.json`、`dataset_fingerprint.json`、`predictions/val.bbox.json` 和 `predictions/test.bbox.json`。组合来源必须非空、不重复且已注册，调整权重使用 `weights`。

默认严格校验每个来源的 `evaluation/val_inference_summary.json` 和 `evaluation/test_inference_summary.json`，单模型导出也必须校验。两份摘要至少包含：

```json
{
  "checkpoint_sha256": "实际推理权重内容的64位小写十六进制SHA256",
  "metadata_sha256": "该split元数据文件的SHA256",
  "prediction_sha256": "该split预测文件的SHA256",
  "predict": {"imgsz": 960, "conf": 0.001, "max_det": 100}
}
```

`predict` 应记录实际生效的推理选项。验证和测试必须使用相同的权重内容指纹及推理选项；权重文件路径可以因迁移而不同。元数据和预测文件指纹分别与实际文件核对。新的 YOLO 推理 worker 自动记录这些字段，并检查权重和元数据在推理期间未发生变化。接入其他框架时，应在生成预测时记录同样的摘要，不能事后用当前权重推断旧预测使用的权重。

历史来源缺少记录时，默认在启动搜索前报错。仅做历史预测重放可显式传入 `--allow-unverified-sources`：该选项产生警告，并在 `provenance.json`、`selected/test_sources.json`、`summary.json` 及报告中标记未验证状态；已知的指纹或推理选项冲突不会被放行。它不能补足历史推理证据。

## 运行与测试

分析依赖使用独立环境，不改变训练环境：

```bash
PYTHONPATH=src uv run --no-project --python 3.10 \
  --with numpy==1.26.4 --with pycocotools==2.0.11 --with ensemble-boxes==1.0.9 \
  python scripts/explore_model_ensemble.py \
  --config configs/experiments/ensemble/existing_models.json \
  --output-dir outputs/analysis/model_ensemble_rerun --workers 3 \
  --allow-unverified-sources
```

输出目录必须不存在。上述历史配置需要本地原始运行产物；新来源具备完整摘要时去掉兼容选项。分析依赖的传递版本尚未单独锁定。

项目完整测试命令：

```bash
uv run --no-sync python -m unittest discover -s tests -v
```

默认开发环境可能跳过可选分析依赖测试，需另运行真实 WBF 和 COCO 搜索测试：

```bash
PYTHONPATH=src:tests uv run --no-project --python 3.10 \
  --with numpy==1.26.4 --with pycocotools==2.0.11 --with ensemble-boxes==1.0.9 \
  --with pillow==12.3.0 --with pyyaml \
  python -m unittest test_stage1.EnsembleTests test_stage1.EnsemblePipelineTests -v
```

空预测使用合法的空 COCO 检测对象计算指标，含 GT 的类别 AP/AR 为零，无 GT 的类别或面积范围保留 COCO 的未定义语义。课程原始 evaluator 不支持空列表，因此空候选跳过其独立复核并保存 `course_evaluator.json` 原因；非空候选仍使用原始 evaluator。项目原有规则仍禁止导出全空提交。

目前搜索、复核和测试导出仍在同一脚本中；尚未实现独立冻结配方 CLI、断点续跑或按图流式处理。完整报告中的补充 bootstrap 和消融脚本仍保存在历史运行产物中。
