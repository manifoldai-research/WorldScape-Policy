"""Export trained Wan, T5, projector and the matching Qwen teacher as one native policy."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from worldscape_policy.checkpoint import (
    CheckpointTransformArtifact, ConversionReport, ConversionResult, GroupCoverage,
    load_checkpoint_state_dict, save_native_checkpoint, source_checkpoint_fingerprint,
    validate_native_checkpoint_artifacts,
)
from worldscape_policy.conditioning.vlm.qwen_tshape import TARGET, load_teacher, model_identity
from worldscape_policy.model_config import ModelConfig


def export(source, output, base, adapter):
    from transformers import AutoProcessor

    if output.exists():
        raise FileExistsError(output)
    validate_native_checkpoint_artifacts(source)
    config = yaml.safe_load((source / "model_config.yaml").read_text())
    model = ModelConfig.from_dict(config).model
    auto = model.condition_router.auto
    if (auto is None or auto.feature_mode != "joint_t5_vlm" or auto.vlm.target != TARGET
            or auto.vlm.parameters["feature_identity"] != model_identity(base, adapter)):
        raise ValueError("The selected Qwen base and adapter must match the training feature cache")
    state = load_checkpoint_state_dict(source)
    prefix = "condition_router.auto.vlm.encoder.vl_model."
    if any(key.startswith(prefix) for key in state):
        raise ValueError("Expected a cache-trained checkpoint")
    if ("condition_router.auto.projector.weight" not in state
            or not any(key.startswith("condition_router.interactive.t5.") for key in state)):
        raise ValueError("Missing trained projector or T5 weights")
    qwen = load_teacher(base, adapter).merge_and_unload()
    state.update((prefix + key, value) for key, value in qwen.state_dict().items())
    coverage = GroupCoverage(len(state), sum(x.numel() for x in state.values()),
                             {str(x.dtype) for x in state.values()})
    result = ConversionResult(state, ConversionReport(source_tensors=len(state),
        converted_tensors=len(state), groups={"native_training": coverage}), "joint-t5-vlm-v1")
    model_cfg = config["model"]
    model_cfg["condition_router"]["interactive"]["t5"]["parameters"]["tokenizer_path"] = None
    digest, records = source_checkpoint_fingerprint(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "model"
        processor_dir = staging / "qwen_processor"
        processor_dir.mkdir(parents=True)
        AutoProcessor.from_pretrained(base, local_files_only=True).save_pretrained(processor_dir)
        qwen.config._name_or_path = ""
        qwen.config.save_pretrained(processor_dir)
        save_native_checkpoint(result, staging, model_variant="wsp2.5-preview-5b",
            source_checkpoint_hash=digest, source_files=records, model_config=config,
            generation_config=yaml.safe_load((source / "generation_config.yaml").read_text()),
            normalization=json.loads((source / "normalization.json").read_text()),
            transform_bundle=CheckpointTransformArtifact.read(source / "transform_bundle.json"),
            tokenizer_source=source / "tokenizer", provenance={"exporter": "joint_t5_vlm"})
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "base", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.base, args.adapter)
