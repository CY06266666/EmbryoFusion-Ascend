# EmbryoFusion-Ascend

在鲲鹏与昇腾 910B 服务器上加载 CANN 8.2.RC1 环境，使用 Python 3.10。将 [FEMI](https://huggingface.co/ihlab/FEMI) 的本地权重和配置放入 `weights/FEMI/`。

在 `data/roi_manifest.csv` 中填写 `sample_id,frame_dir`，帧目录相对于 `data/roi_frames/`。`data/clinical.csv` 需包含 `sample_id,patient_id,age,fh,lb,n_frames` 及 `configs/columns.json` 指定的特征列。

```bash
python -m pip install -r requirements.txt
bash tools/extract_8devices.sh data/roi_manifest.csv data/roi_frames weights/FEMI runs/video
python tools/join_features.py --clinical data/clinical.csv --features runs/video/video_features.csv \
  --template configs/columns.json --manifest-out data/features.json --out data/dataset.csv
python -m embryo_fusion.train cv --data data/dataset.csv --features data/features.json --out-dir runs/cv
```

默认每张昇腾卡启动一个编码进程，共使用八张卡，单卡运行时设置 `DEVICE_COUNT=1`。鲲鹏 CPU 负责 PCA 和 CatBoost 训练。胎心和活产的折外预测分数保存在 `runs/cv/predictions_seedmean.csv`，评价指标见 `runs/cv/metrics_seedmean.csv`。
