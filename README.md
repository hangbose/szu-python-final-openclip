# 用 NumPy 实现 OpenCLIP ViT-B-32 双向图文检索

深圳大学《Python 程序设计》期末项目。输入英文描述可以找出图库中最相近的图片，输入图片可以找到对应的图注和新闻标题。程序从候选库里选取已有文本，不生成新图注。

## 复现方法

在装有 Python 3.13 的环境中，解压课程包 `Python_Final_Project.zip`，将其中的 `openclip.npz` 和整个 `demo_data/` 目录复制到本仓库根目录。运行前应有以下文件。

```text
.
├── clip.py
├── image_encoder.py
├── text_encoder.py
├── preprocess_image.py
├── preprocess_text.py
├── test.py
├── test_cli.py              # 无需权重的命令行回归测试
├── requirements.txt
├── openclip.npz             # 课程包提供的微调权重和 BPE 合并表
└── demo_data/               # 课程包提供的样例与独立参考结果
    ├── cases.json
    ├── reference.npz
    └── images/
```

从该目录运行下列命令。

```bash
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "a bowl of ice cream"
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

直接执行 `python test.py` 可进入交互模式，连续输入文字或图片路径，输入 `q` 退出。加上 `--output results` 可以保留匹配的图片、文字和分数。重复导出时会依次新建 `text-2`、`text-3` 等目录，保留之前的结果。

课程权重和新闻数据没有随源码公开。默认的 10 对样例无需下载其他数据，也不依赖根目录的 `data.csv`。

可选的 `--full-gallery` 还需要上级目录下的 `datasets/sources.csv`、对应的图片和 `openclip_teacher/runs/current/gallery.npz`。特征包需包含与两组特征逐行对应的字符串数组 `article_ids`。程序按文章 ID 匹配 CSV，缺少 ID、存在重复或两边记录不一致时会停止。学生包不含这个全量特征库，本文结果均来自默认样例。

## 实现分工

| 文件 | 对应任务 | 主要功能 |
| --- | --- | --- |
| [image_encoder.py](image_encoder.py) | TODO-01 至 06 | 将图像拆成 49 个图块，完成分头、注意力、两次残差连接和视觉编码，取 CLS 向量投影到 512 维。 |
| [text_encoder.py](text_encoder.py) | TODO-07 | 使用因果掩码运行 12 层 Transformer，取首个 EOT 位置的表示并投影。 |
| [clip.py](clip.py) | TODO-08、09 | 用归一化特征计算余弦相似度，将图找文和文找图两个方向的交叉熵取平均。 |
| [preprocess_image.py](preprocess_image.py) | 课程提供 | 缩放、中心裁剪、通道变换与像素标准化。 |
| [preprocess_text.py](preprocess_text.py) | 课程提供 | 字节级 BPE 分词，加入起止标记，补齐或截断到 77 个位置。 |
| [test.py](test.py) | 课程提供，补充命令行保护 | 构建候选库，核对参考结果，执行双向检索和交互查询。 |

教师提供的数值检查和排序断言保持原样。命令行补充了长文本识别和重复导出保护，并会拒绝在关闭断言或启用完整图库时运行样例检查。复测这些边界情况可运行 `python -m unittest -v test_cli`。

图像和文本各自编码成单位向量。相似度矩阵的每行对应一张图片，每列对应一条文本。给定图片就沿行排序，给定文本就沿列排序。实验直接使用课程提供的权重进行推理。

## 本地复验结果

本次使用 Python 3.13.14、NumPy 2.5.2 和 Pillow 12.3.0。

| 检查项 | 结果 |
| --- | --- |
| 文本 token 序列 | 与教师参考逐项一致 |
| 图像、文本嵌入 | 均通过 FP32 参考检查，`rtol=5e-4`、`atol=5e-5` |
| 对称对比损失 | 约 `1.2922e-5`，有限且非负 |
| 文字找图 / 图片找文字 | 5/5 和 5/5 通过 |

10 个测试用例是预先挑选的成功样例，每次从 10 个候选项中取第一名。这些结果只验证实现和样例排序，不能据此推算全部 20,000 条记录上的检索准确率。
