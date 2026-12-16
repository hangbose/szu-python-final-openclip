# 用 NumPy 实现 OpenCLIP ViT-B-32 双向图文检索

深圳大学《Python 程序设计》期末项目。输入英文描述可以找出图库中最相近的图片，输入图片可以找到对应的图注和新闻标题。程序从候选库里选取已有文本，不生成新图注。

## 常用入口

| 目的 | 在项目根目录运行 | Windows 快捷入口 |
| --- | --- | --- |
| 核对 10 个课程样例 | `python test.py --check` | |
| 在 10 对样例里交互检索 | `python test.py` | |
| 在 20,000 对图文里检索 | `python -m full_gallery --interactive` | 双击 `全量检索.cmd` |
| 复测全量 Top 1、5、10 命中率 | `python -m full_gallery --evaluate` | 双击 `复测全量指标.cmd` |
| 运行离线单元测试 | `python -m unittest discover -s tests -v` | |

启动器使用 Windows 的 Python 3.13。完整克隆仓库后即可检索和复测，首次查询会按需从图片包中读出命中的 JPEG。详见[全量测试说明和结果](full_gallery/README.md)。

## 复现方法

使用 Python 3.11 或 3.13。请先安装 [Git LFS](https://git-lfs.com/)，完整下载约 1.52 GB 的模型和数据。

**从旧版本更新时，请先备份再拉取。** 旧版忽略的 `openclip.npz`、`data.csv` 和整个 `demo_data/` 目录现已纳入版本管理。更新前请把现有的这三项移到仓库外的独立备份目录，核对备份能打开后，再运行 `git lfs install`、`git pull --ff-only` 和 `git lfs pull`。如果本地修改过权重或样例，请保留备份，按需在单独的副本中使用，避免覆盖。也可以保留旧目录，在另一个空目录中重新克隆。

首次下载可直接运行以下命令。

```bash
git lfs install
git clone https://github.com/hangbose/szu-python-final-openclip.git
cd szu-python-final-openclip
git lfs pull
python -m pip install -r requirements.txt
python test.py --check
python -m full_gallery --evaluate
```

可通过 `git lfs fsck` 核对大文件。GitHub 网页下载的 ZIP 可能只含指针文件。Windows 有多套 Python 时，可将上面的 `python` 换成 `py -3.13`。

## 文件位置

```text
.
├── clip.py
├── image_encoder.py
├── text_encoder.py
├── preprocess_image.py
├── preprocess_text.py
├── test.py
├── full_gallery/            # 全量检索、图片恢复、加速建库和评估代码
│   └── data/                # 发布的配对特征、评估结果和 20 个原图包
├── .full_gallery/           # 运行时生成的本地缓存，不随仓库分发
├── tests/                   # 课程 CLI、全量数据和排名的回归测试
├── submission/              # 仅本地保留的课程报告与源文件
├── 全量检索.cmd
├── 复测全量指标.cmd
├── requirements.txt
├── data.csv                 # 20,000 条源记录，只有全量功能需要
├── openclip.npz             # 课程包提供的微调权重和 BPE 合并表
└── demo_data/               # 课程包提供的样例与独立参考结果
    ├── cases.json
    ├── reference.npz
    └── images/
```

从该目录运行下列命令。

```bash
python test.py --text "a bowl of ice cream"
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -m full_gallery --text "a basketball player" --output results
```

直接执行 `python test.py` 可进入交互模式，连续输入文字或图片路径，输入 `q` 退出。加上 `--output results` 可以保留匹配的图片、文字和分数。重复导出时会依次新建 `text-2`、`text-3` 等目录，保留之前的结果。

仓库包含课程微调的 ViT-B-32 权重、原始 `data.csv`、演示资料和全部 20,000 张与清单校验值一致的 JPEG。发布的权重已移除训练电脑的本地路径，模型参数和 BPE 合并表保持不变。新闻材料来自《纽约时报》和 [N24News 数据集](https://github.com/billywzh717/N24News)。引用研究请参阅 [Wang 等人，LREC 2022](https://aclanthology.org/2022.lrec-1.729/)。

原入口 `python test.py --full-gallery` 也能查询全库。如果上级目录中有教师资源，沿用 `datasets/sources.csv`、对应图片和 `openclip_teacher/runs/current/gallery.npz`，按 `article_ids` 对齐记录。两个教师文件都不存在时，程序优先使用本机重建的特征库，否则使用仓库附带的配对特征。课程样例检查 `--check` 和全量检索 `--full-gallery` 分开运行。

## 实现分工

| 文件 | 对应任务 | 主要功能 |
| --- | --- | --- |
| [image_encoder.py](image_encoder.py) | TODO-01 至 06 | 将图像拆成 49 个图块，完成分头、注意力、两次残差连接和视觉编码，取 CLS 向量投影到 512 维。 |
| [text_encoder.py](text_encoder.py) | TODO-07 | 使用因果掩码运行 12 层 Transformer，取首个 EOT 位置的表示并投影。 |
| [clip.py](clip.py) | TODO-08、09 | 用归一化特征计算余弦相似度，将图找文和文找图两个方向的交叉熵取平均。 |
| [preprocess_image.py](preprocess_image.py) | 课程提供 | 缩放、中心裁剪、通道变换与像素标准化。 |
| [preprocess_text.py](preprocess_text.py) | 课程提供 | 字节级 BPE 分词，加入起止标记，补齐或截断到 77 个位置。 |
| [test.py](test.py) | 课程提供，补充命令行保护 | 构建候选库，核对参考结果，执行双向检索和交互查询。 |

教师提供的数值检查和排序断言保持原样。命令行补充了长文本识别和重复导出保护，并会拒绝在关闭断言或启用完整图库时运行样例检查。复测这些边界情况可运行 `python -m unittest -v tests.test_cli`。

图像和文本各自编码成单位向量。相似度矩阵的每行对应一张图片，每列对应一条文本。给定图片就沿行排序，给定文本就沿列排序。实验直接使用课程提供的权重进行推理。

## 课程样例复验结果

本次使用 Python 3.13.14、NumPy 2.5.2 和 Pillow 12.3.0。

| 检查项 | 结果 |
| --- | --- |
| 文本 token 序列 | 与教师参考逐项一致 |
| 图像、文本嵌入 | 均通过 FP32 参考检查，`rtol=5e-4`、`atol=5e-5` |
| 对称对比损失 | 约 `1.2922e-5`，有限且非负 |
| 文字找图 / 图片找文字 | 5/5 和 5/5 通过 |

10 个测试用例是预先挑选的成功样例，每次从 10 个候选项中取第一名。这些结果只验证实现和样例排序，不能据此推算全部 20,000 条记录上的检索准确率。
