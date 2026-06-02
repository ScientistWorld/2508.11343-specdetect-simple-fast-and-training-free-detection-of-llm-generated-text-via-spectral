# Evaluation Targets

Optimize `auc_human_positive` on the black-box XSum experiments while keeping
the benchmark resource constraints visible. The evaluator may write
method-specific diagnostic fields for supported artifacts, but diagnostics with
zero coefficients in `reference.json` are not formal optimization targets.

Targets:

- `xsum_qwen_blackbox_scaled/specdetect/auc_human_positive`
- `xsum_qwen_blackbox_scaled/specdetect/proxy_params_B`
- `xsum_qwen_blackbox_scaled/specdetectpp/auc_human_positive`
- `xsum_qwen_blackbox_scaled/specdetectpp/contrast_samples`
- `xsum_qwen_blackbox_scaled/specdetectpp/proxy_params_B`
- `xsum_qwen_blackbox_short/specdetect/auc_human_positive`
- `xsum_qwen_blackbox_short/specdetect/proxy_params_B`
- `xsum_qwen_blackbox_short/specdetectpp/auc_human_positive`
- `xsum_qwen_blackbox_short/specdetectpp/contrast_samples`
- `xsum_qwen_blackbox_short/specdetectpp/proxy_params_B`
