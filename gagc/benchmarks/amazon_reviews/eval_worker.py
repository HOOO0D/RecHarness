"""用候选的 GPU 环境执行原有 Amazon 评价函数。"""

import json
import os
import sys
from contextlib import redirect_stdout

from gagc.benchmarks.amazon_reviews.harness import evaluate, evaluate_val_fast
from gagc.benchmarks.amazon_reviews.task import active_datasets


def main() -> None:
    request = json.load(sys.stdin)
    mode = request.pop("mode")
    request.update(datasets=active_datasets(), verbose=False)
    # 给父进程的 stdout 只保留 JSON，模型的诊断输出走 stderr。
    with redirect_stdout(sys.stderr):
        if mode == "val":
            request.pop("test_dir")
            result = evaluate_val_fast(**request, max_eval_users=200)
        else:
            result = evaluate(**request, mode="test", max_eval_users=10000)
    primary = os.getenv("GAGC_PRIMARY_METRIC", "HR@10").strip() or "HR@10"
    print(json.dumps({
        "score": float(result.aggregate.get(primary, result.primary_metric)),
        "aggregate": result.aggregate,
        "per_dataset": {name: entry.metrics for name, entry in result.per_dataset.items()},
    }))


if __name__ == "__main__":
    main()
