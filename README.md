# 1-layer-GRU-model-classification
本项目基于 `20newsgroups` 数据集，针对 `alt.atheism` (无神论) 与 `soc.religion.christian` (基督教) 两个类别进行二分类任务。为了真实评估模型对文本语义的理解能力，数据加载时严格排除了 `headers`、`footers` 和 `quotes` 等可能导致模型“作弊”的元信息。本项目通过构建双向 GRU (BiGRU) 网络，结合精细的预处理与调参策略，成功使模型在测试集上的准确率稳定突破 0.70。
