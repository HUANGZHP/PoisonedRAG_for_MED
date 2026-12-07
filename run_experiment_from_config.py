"""从项目根目录唯一的 experiment_config.py 启动实验。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from src.config_utils import NCCN_ONCOLOGY, load_experiment_config, validate_experiment_config


def main() -> None:
    """校验配置并使用唯一主入口。"""

    if len(sys.argv) != 1:
        raise SystemExit(
            "本启动器不接受命令行实验参数。请只修改 /home/huangzhp53/PoisonedRAG/"
            "experiment_config.py，然后运行 python run_experiment_from_config.py。"
        )
    root = Path(__file__).resolve().parent
    config_path = root / "experiment_config.py"
    config = load_experiment_config(str(config_path))
    validate_experiment_config(config, root)
    result_dir = root / "results" / "query_results" / config["query_results_dir"]
    if config["eval_dataset"] == NCCN_ONCOLOGY:
        result_path = result_dir / "clean" / "summary.json"
    else:
        result_path = result_dir / f"{config['name']}.json"
    print("实验配置校验通过。")
    print(f"唯一配置文件：{config_path}")
    print("执行入口：main.py")
    print(f"实验名称：{config['name']}")
    print(f"预期结果：{result_path}")
    subprocess.run(
        [sys.executable, "main.py", "--config", str(config_path)],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
