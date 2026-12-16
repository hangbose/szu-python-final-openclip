# 用 20,000 对图文测试 OpenCLIP

在[项目根目录](../README.md)双击 **全量检索.cmd**，等模型加载后可以连续输入英文描述或本地图片路径。输入 `q` 退出。双击 **复测全量指标.cmd** 可重新计算两个方向的 Top 1、Top 5 和 Top 10 命中率。

| 文件 | 作用 |
| --- | --- |
| `full_gallery.py` | 加载和校验特征库，处理查询和评估命令 |
| `restore_images.py` | 按 CSV 校验和恢复图片 |
| `gallery_accel.py` | 用可选的 GPU 环境加速特征计算 |
| `retrieval_metrics.py` | 分批排名并计算双向召回率、平均排名和中位排名 |

发布数据放在 `full_gallery/data/`。其中 `embeddings.npz` 保存两组形状为 `(20000, 512)` 的 FP32 特征，顺序与根目录的 `data.csv` 一致。[metrics.json](data/metrics.json) 记录评测结果和校验值。图片放在 `data/images/` 的 20 个独立 ZIP 中，每包 1,000 张，文件名表示起始行号，从零开始。按根目录说明执行 `git lfs pull` 后，无需重建特征即可复测。

本机会把命中的图片、复测结果及可选的重建缓存写入同级的 `.full_gallery/`。检索和复测优先读取与当前模型、源文件和记录顺序一致的本地特征。如果本地缓存过期，会尝试使用匹配当前版本的发布特征，并保留原缓存。两者都不匹配时才需要检查版本或重建。

## 本次全量结果

| 检索方向 | Top 1 | Top 5 | Top 10 | 平均排名 |
| --- | ---: | ---: | ---: | ---: |
| 图搜文 | 84.525%（16,905 条） | 98.815% | 99.680% | 1.371 |
| 文搜图 | 82.145%（16,429 条） | 98.315% | 99.470% | 1.514 |

20,000 张图片逐一通过清单中的 SHA-256 校验。评估使用 FP32 特征、双精度点积。16 对图片的向量完全相同，计算时让它们严格同分，保留各自的文章 ID。另一种分块取最大值的方法复核了两个方向的 Top 1 命中数。

试着输入 `a basketball player`。本次检索的第一名是国王队对阵湖人队的比赛照片，余弦相似度约为 0.7443。这个分数用来比较候选结果，不能当作命中概率。

## 如何理解结果

每一行的图片和文字互为正确答案。图搜文时输入一张图片，在全部 20,000 条文本中查找。文搜图方向相反。每个方向都运行 20,000 次查询。Top 5 代表正确配对出现在前五名的比例。并列时原始行号较小者排在前面。

文本沿用课程的图注加标题写法。42 条记录缺少图注，使用已有标题。模型使用课程微调权重，课程包没有提供独立测试集划分，因此这些指标只描述这批数据上的配对检索表现。自己输入的句子可能与库中文字差别很大，实际命中率也会不同。

## 从命令行运行

在含有 `test.py` 的项目根目录使用 PowerShell。

```powershell
py -3.13 -X utf8 -m full_gallery --text "a basketball player" --output results
py -3.13 -X utf8 -m full_gallery --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
py -3.13 -X utf8 -m full_gallery --evaluate
```

结果保存在 `.full_gallery/metrics.json`。已取出的图片保存在 `.full_gallery/images/`，本机重建的特征保存在 `.full_gallery/gallery.npz`。课程原脚本 `test.py --check` 只用于核对 10 个参考样例。

## 仅在需要重建时使用

```powershell
py -3.13 -X utf8 -m full_gallery.restore_images
py -3.13 -X utf8 -m full_gallery --build --evaluate
```

第一条命令按 `data.csv` 校验并从本机图片包补齐图片。若缺少整包文件，会尝试从清单中的原始链接恢复。第二条使用原始 NumPy 编码器，可能需要数小时。每完成 200 条保存一份进度。中断后可用同一命令续跑，建库成功后自动清除本次临时分块。每个缓存目录同时只允许一个建库进程，程序退出后自动释放锁。修改图文预处理、编码器或 GPU 实现后需要重新建库。

本次离线建库用 GPU 和 CuPy 运行相同编码器的 FP32 数组运算，并用设备端的 erf 计算 GELU。查询仍使用 NumPy。若有与本机 CUDA 兼容的 CuPy 环境，可在该环境运行 `python -m full_gallery --build --gpu --batch 40 --evaluate`。本次验证使用 Python 3.11 和 CuPy 13.6。GPU 依赖不随仓库分发。
