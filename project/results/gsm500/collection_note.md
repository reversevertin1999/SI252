# GSM8K 正式采集口径

六份正式轨迹统一使用 Transformers 的单束贪心生成。采集器显式传入 `use_model_defaults=False`、`do_sample=False`、`num_beams=1`，每道预热题和正式题逐 token 检查生成 ID 是否等于计分时的 argmax。正式轨迹的版本为 `gsm-numeric-v3-strict-greedy`，每行包含 `greedy_argmax_verified`。

首次启动时，Transformers 4.57.6 依据 Llama 权重自带的配置版本重新启用了采样。该次 Llama 的 124 条记录和首次 Qwen 的 500 条记录均已隔离在项目本地缓存。Qwen 首次实际采用贪心；重新采集使六个模型使用相同的 token 校验和计时路径。统计正式采集耗时时，模型计时表计入每个正式进程的加载和独立预热，首次隔离运行的时间另计。

此前 20 题先导实验中 Llama 同样采用采样。正式评估用先导实验的延迟和按正式响应格式重算的字节数固定比较网格；模型选择、训练和报告的正确率仅使用正式轨迹。
