"""Translate the standalone VLM recipe into ms-swift's native SFT arguments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def swift_options(config: DictConfig) -> dict[str, Any]:
    if not isinstance(config.get("vlm"), DictConfig):
        raise ValueError(
            "training.train_vlm_only requires a vlm section (see configs/vlm/sft.yaml)"
        )
    vlm = OmegaConf.to_container(config.vlm, resolve=True, throw_on_missing=True)
    assert isinstance(vlm, dict)
    unknown = vlm.keys() - {"model", "dataset", "output_dir", "adapter", "args"}
    if unknown:
        raise ValueError(f"Unknown vlm keys {sorted(unknown)}; put ms-swift options under vlm.args")
    for field in ("model", "dataset", "output_dir"):
        if not vlm.get(field):
            raise ValueError(f"vlm.{field} is required")
    datasets = vlm["dataset"]
    if isinstance(datasets, str):
        datasets = [datasets]
    if not isinstance(datasets, list) or not all(
        isinstance(d, str) and d.strip() for d in datasets
    ):
        raise ValueError("vlm.dataset must be a dataset name/path or a list of them")

    options = vlm.get("args", {})
    if not isinstance(options, dict):
        raise ValueError("vlm.args must be a mapping of ms-swift SftArguments")
    options = dict(options)
    duplicates = options.keys() & {"model", "dataset", "output_dir"}
    if duplicates:
        raise ValueError(f"Set {sorted(duplicates)} directly under vlm")
    if options.get("tuner_type", "lora") != "lora":
        raise ValueError("The VLM LoRA stage requires tuner_type=lora")
    options.update(
        model=vlm["model"], dataset=datasets, output_dir=vlm["output_dir"], tuner_type="lora"
    )

    adapter = vlm.get("adapter")
    if adapter:
        path = Path(adapter).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"VLM dataset adapter file does not exist: {path}")
        plugins = options.get("external_plugins", [])
        if not isinstance(plugins, list):
            raise ValueError("vlm.args.external_plugins must be a list of plugin paths")
        options["external_plugins"] = [str(path.resolve()), *plugins]
    return options


def run_vlm_sft(config: DictConfig) -> None:
    options = swift_options(config)
    try:
        from swift.arguments import SftArguments
        from swift.pipelines import sft_main
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Missing VLM training dependency {exc.name!r}. Install the optional "
            "vlm extra as described in docs/vlm-finetuning.md."
        ) from exc

    # torchrun already gives each worker its rank. Calling the pipeline directly
    # avoids spawning another distributed launcher inside every WSP process.
    if options.get("model_type") == "wsp_qwen3_vl_head":
        from . import head_window  # noqa: F401 -- register the planning template

    sft_main(SftArguments(**options))
