from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from module.onnx_runtime import load_single_model_bundle
from module.wdtagger import constants
from module.wdtagger.model_loader import _load_parent_map
from module.wdtagger.model_loader import load_model_and_tags as _load_model_and_tags
from module.wdtagger.outputs import write_sidecar_caption, write_tags_json
from module.wdtagger.preprocess import (
    load_and_preprocess_batch,
    load_siglip2_rgb_batch,
)
from module.wdtagger.runner import _SimpleBatch, _collect_image_uris
from module.wdtagger.tag_assembly import (
    assemble_final_tags,
    assemble_tags_json,
    get_tags_official,
    process_tags,
)
from utils.console_util import print_exception
from utils.wdtagger_siglip2 import (
    Siglip2InferenceContext,
    is_cl_tagger_v2_repo,
    load_cl_tagger_v2_bundle,
    process_siglip2_batch,
)

# ── Ensemble model list ────────────────────────────────────────────────
ENSEMBLE_MODELS = [
    "cella110n/cl_tagger_v2",
    "cella110n/cl_tagger",
    "SmilingWolf/wd-eva02-large-tagger-v3",
    "SmilingWolf/wd-vit-large-tagger-v3",
    "SmilingWolf/wd-vit-tagger-v3",
    "SmilingWolf/wd-swinv2-tagger-v3",
]

_MODEL_SHORT_NAME = {
    "cella110n/cl_tagger_v2": "cl_tagger_v2",
    "cella110n/cl_tagger": "cl_tagger",
    "SmilingWolf/wd-eva02-large-tagger-v3": "wd_eva02_large",
    "SmilingWolf/wd-vit-large-tagger-v3": "wd_vit_large",
    "SmilingWolf/wd-vit-tagger-v3": "wd_vit",
    "SmilingWolf/wd-swinv2-tagger-v3": "wd_swinv2",
}

# Per-model confidence threshold for the initial tag extraction (get_tags_official).
MODEL_EXTRACT_THRESHOLDS: Dict[str, float] = {
    "cella110n/cl_tagger_v2": 0.40,
    "cella110n/cl_tagger": 0.40,
    "SmilingWolf/wd-eva02-large-tagger-v3": 0.20,
    "SmilingWolf/wd-vit-large-tagger-v3": 0.20,
    "SmilingWolf/wd-vit-tagger-v3": 0.20,
    "SmilingWolf/wd-swinv2-tagger-v3": 0.20,
}

# Per-model confidence threshold for filtering tags before they enter the ensemble merge.
MODEL_MERGE_THRESHOLDS: Dict[str, float] = {
    "cella110n/cl_tagger_v2": 0.55,
    "cella110n/cl_tagger": 0.55,
    "SmilingWolf/wd-eva02-large-tagger-v3": 0.35,
    "SmilingWolf/wd-vit-large-tagger-v3": 0.35,
    "SmilingWolf/wd-vit-tagger-v3": 0.35,
    "SmilingWolf/wd-swinv2-tagger-v3": 0.35,
}

# Regex patterns for tag deduplication: within each matched group, only the highest-confidence tag survives.
# Group 1 — character identity (always applied).
IDENTITY_PATTERNS: List[str] = [
    r'^\d+boys?$|^\d+girls?$',  # 1boy, 1girl, 2boys, 2girls, …
    r'^furry (male|female)$',   # furry male / furry female
]
# Group 2 — character attributes (only applied for single-character images).
CHARACTERISTIC_PATTERNS: List[str] = [
    r'^(?!animal ears$)\S+ ears$',
    r'^\S+ eyes$',
    r'^\S+ boy$',
]

MULTI_CHAR_PATTERN = re.compile(r'^(?:[2-9]|\d{2,})boys?$|^(?:[2-9]|\d{2,})girls?$')


def deduplicate_by_patterns(tag_dict: Dict[str, float], patterns: List[str]) -> None:
    """For each regex, among matching tags keep only the one with highest confidence."""
    for pattern in patterns:
        matching = {t: c for t, c in tag_dict.items() if re.match(pattern, t)}
        if len(matching) <= 1:
            continue
        best = max(matching, key=matching.get)
        for t in list(matching):
            if t != best:
                del tag_dict[t]


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ensemble multiple WD tagger models — run all models, merge & deduplicate tags, output final result."
    )
    parser.add_argument("train_data_dir", type=str, help="Directory containing images to process")
    parser.add_argument("--model_dir", type=str, default="wd14_tagger_model", help="Directory to store/download models")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference (per model)")
    parser.add_argument("--caption_extension", type=str, default=".txt", help="Extension for caption files")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to write final output (default: alongside images)")
    parser.add_argument("--remove_underscore", action="store_true", help="Replace underscores with spaces in output tags")
    parser.add_argument("--frequency_tags", action="store_true", help="Sort final tags by merged confidence (descending)")
    parser.add_argument("--add_tags_threshold", action="store_true", help="Append merged confidence after each tag (e.g. 'tag:0.87')")
    parser.add_argument("--remove_parents_tag", action="store_true", help="Remove parent tags if a child tag is present")
    parser.add_argument("--only_json", action="store_true", help="Only write JSON output, skip caption files")
    parser.add_argument("--json_name", type=str, default="tags.json", help="Output JSON filename (default: tags.json)")
    parser.add_argument("--caption_separator", type=str, default=", ", help="Separator for caption tags")
    parser.add_argument("--force_download", action="store_true", help="Force re-download all models")
    parser.add_argument("--overwrite", action="store_true", help="Re-run models even if intermediate JSON already exists")
    return parser


def _build_model_args(train_data_dir: str, repo_id: str, cli_args: argparse.Namespace) -> argparse.Namespace:
    """Build a Namespace suitable for running a single model internally."""
    extract_thresh = MODEL_EXTRACT_THRESHOLDS.get(repo_id, 0.35)
    return argparse.Namespace(
        train_data_dir=train_data_dir,
        repo_id=repo_id,
        model_dir=cli_args.model_dir,
        force_download=cli_args.force_download,
        batch_size=cli_args.batch_size,
        caption_extension=cli_args.caption_extension,
        thresh=extract_thresh,
        general_threshold=extract_thresh,
        character_threshold=extract_thresh,
        overwrite=True,
        remove_underscore=True,
        undesired_tags="",
        frequency_tags=True,
        add_tags_threshold=True,
        append_tags=False,
        use_rating_tags=False,
        use_quality_tags=False,
        use_model_tags=False,
        use_rating_tags_as_last_tag=False,
        character_tags_first=False,
        always_first_tags=None,
        caption_separator=", ",
        tag_replacement=None,
        character_tag_expand=False,
        remove_parents_tag=True,
        merge_batch_size=100,
        lance_update_mode="none",
        no_lance=True,
        only_json=True,
        json_name="",
        cl_tagger_v2_version="v2_01a",
        output_dir=None,
    )


def process_batch(images, session, input_name):
    """Run ONNX inference, auto-detect whether sigmoid is already baked into the model."""
    try:
        if isinstance(input_name, Siglip2InferenceContext):
            return process_siglip2_batch(images, session, input_name)

        batch_data = np.ascontiguousarray(np.stack(images))
        raw = session.run(None, {input_name: batch_data})[0]

        # If all values already lie inside [0, 1] the model includes sigmoid.
        if raw.min() >= 0.0 and raw.max() <= 1.0:
            return raw

        # Otherwise treat as logits and apply sigmoid.
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    except Exception as e:
        print_exception(constants.console, e, prefix="Batch processing error")
        return None


def _load_model(args: argparse.Namespace):
    """Load ONNX model + label data + parent map for a single repo."""
    return _load_model_and_tags(
        args,
        load_single_model_bundle_fn=load_single_model_bundle,
        load_cl_tagger_v2_bundle_fn=load_cl_tagger_v2_bundle,
        hf_hub_download_fn=hf_hub_download,
    )


def _run_one_model(
    image_uris: List[str],
    model_args: argparse.Namespace,
    progress: Progress,
    parent_task_id,
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Run one model over all images; return {absolute_image_path: tags_result}."""
    ort_sess, input_name, label_data, parent_to_child_map = _load_model(model_args)
    processed_names = process_tags(label_data, model_args)
    repo_id = model_args.repo_id

    model_results: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    batch_size = model_args.batch_size

    for i in range(0, len(image_uris), batch_size):
        batch_uris = image_uris[i : i + batch_size]

        if is_cl_tagger_v2_repo(repo_id):
            valid_uris, batch_images = load_siglip2_rgb_batch(batch_uris)
        else:
            is_cl_tagger = repo_id.startswith("cella110n/cl_tagger")
            batch_images = load_and_preprocess_batch(batch_uris, is_cl_tagger)
            valid_uris = batch_uris

        if not batch_images:
            progress.update(parent_task_id, advance=len(batch_uris))
            continue

        probs = process_batch(batch_images, ort_sess, input_name)
        if probs is not None:
            for path, prob in zip(valid_uris, probs):
                tags_result = get_tags_official(
                    prob,
                    label_data,
                    model_args.general_threshold,
                    model_args.character_threshold,
                    model_args.use_rating_tags,
                    model_args.use_quality_tags,
                    model_args.use_model_tags,
                    processed_names,
                )
                model_results[str(Path(path))] = tags_result

        progress.update(parent_task_id, advance=len(batch_uris))

    # Let ONNX session be garbage-collected
    del ort_sess
    return model_results


def _merge_all_results(
    all_model_results: List[Dict[str, Dict[str, List[Tuple[str, float]]]]],
    merge_thresholds: Dict[str, float],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Merge per-model results preserving category structure.

    Returns ``{image_path: {category: {tag: max_confidence}}}``.
    """
    merged: Dict[str, Dict[str, Dict[str, float]]] = {}

    for repo_id, model_results in zip(ENSEMBLE_MODELS, all_model_results):
        thresh = merge_thresholds.get(repo_id, 0.0)
        for img_path, tags_result in model_results.items():
            if img_path not in merged:
                merged[img_path] = {}

            for category, tag_list in tags_result.items():
                if category not in merged[img_path]:
                    merged[img_path][category] = {}

                for tag_name, confidence in tag_list:
                    if confidence < thresh:
                        continue
                    prev = merged[img_path][category].get(tag_name, 0.0)
                    if confidence > prev:
                        merged[img_path][category][tag_name] = confidence

    for img_path in merged:
        tag_dict = merged[img_path].get("general")
        if tag_dict is None:
            continue
        # 1) Always apply character-identity deduplication first.
        deduplicate_by_patterns(tag_dict, IDENTITY_PATTERNS)
        # 2) After character dedup, check whether the image still has
        #    multi-character tags (2boys, 2girls, …).  If not, apply
        #    characteristic dedup.
        if not any(MULTI_CHAR_PATTERN.match(t) for t in tag_dict):
            deduplicate_by_patterns(tag_dict, CHARACTERISTIC_PATTERNS)

    return merged


def _load_model_results_from_json(json_path: Path) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Load per-model results from a cached intermediate JSON back into internal format."""
    with json_path.open("r", encoding="utf-8") as jf:
        data = json.load(jf)

    results: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    for img_path, categories in data.items():
        results[img_path] = {}
        for cat, tag_strs in categories.items():
            tags: List[Tuple[str, float]] = []
            for ts in tag_strs:
                if ":" in ts:
                    tag, conf_str = ts.rsplit(":", 1)
                    try:
                        conf = float(conf_str)
                    except ValueError:
                        conf = 0.0
                else:
                    tag = ts
                    conf = 0.0
                tags.append((tag, conf))
            results[img_path][cat] = tags
    return results


def main() -> None:
    args = setup_parser().parse_args()

    # ── 1. Collect image URIs once ────────────────────────────────────
    scan_args = argparse.Namespace(overwrite=True, caption_extension=args.caption_extension)
    image_uris = _collect_image_uris(args.train_data_dir, scan_args)
    if not image_uris:
        constants.console.print("[red]No images found in directory.[/red]")
        return
    constants.console.print(f"[green]Found {len(image_uris)} image(s).[/green]")

    # ── 2. Run every model in the ensemble ────────────────────────────
    all_model_results: List[Dict[str, Dict[str, List[Tuple[str, float]]]]] = []

    intermediate_dir = Path(args.output_dir or args.train_data_dir) / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    with Progress(
        "[progress.description]{task.description}",
        SpinnerColumn(spinner_name="dots"),
        MofNCompleteColumn(separator="/"),
        BarColumn(bar_width=40, complete_style="green", finished_style="bold green"),
        TextColumn("•"),
        TaskProgressColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        expand=True,
    ) as progress:
        constants.console = progress.console

        for repo_id in ENSEMBLE_MODELS:
            short = _MODEL_SHORT_NAME[repo_id]
            task_id = progress.add_task(f"[bold cyan]{short}[/bold cyan]", total=len(image_uris))

            model_args = _build_model_args(args.train_data_dir, repo_id, args)
            json_path = intermediate_dir / f"{short}.json"

            if json_path.exists() and not args.overwrite:
                constants.console.print(f"[dim]Loading cached results for {short}...[/dim]")
                result = _load_model_results_from_json(json_path)
                all_model_results.append(result)
                progress.update(task_id, advance=len(image_uris))
            else:
                try:
                    result = _run_one_model(image_uris, model_args, progress, task_id)
                    all_model_results.append(result)
                    # Save intermediate JSON immediately
                    json_ready = {
                        img: {cat: [f"{t}:{c:.2f}" for t, c in tags] for cat, tags in tags_result.items()}
                        for img, tags_result in result.items()
                    }
                    with json_path.open("w", encoding="utf-8") as jf:
                        json.dump(json_ready, jf, ensure_ascii=False, indent=2)
                except Exception as e:
                    print_exception(constants.console, e, prefix=f"Model {short} failed, skipping")

            progress.remove_task(task_id)

    if not all_model_results:
        constants.console.print("[red]All models failed — nothing to merge.[/red]")
        return

    # ── 3. Merge ──────────────────────────────────────────────────────
    constants.console.print("[bold cyan]Merging ensemble results…[/bold cyan]")
    merged = _merge_all_results(all_model_results, MODEL_MERGE_THRESHOLDS)

    # ── 4. Load parent→child map if needed ────────────────────────────
    parent_to_child_map: Dict[str, List[str]] = {}
    if args.remove_parents_tag:
        parent_args = argparse.Namespace(
            model_dir=args.model_dir,
            force_download=args.force_download,
            remove_parents_tag=True,
            remove_underscore=args.remove_underscore,
        )
        try:
            parent_to_child_map = _load_parent_map(parent_args, hf_hub_download_fn=hf_hub_download)
        except Exception as e:
            print_exception(constants.console, e, prefix="Failed to load parent tag map")

    # ── 5. Assemble & write final output ──────────────────────────────
    final_args = argparse.Namespace(
        thresh=0.0,
        general_threshold=0.0,
        character_threshold=0.0,
        use_rating_tags=False,
        use_quality_tags=False,
        use_model_tags=False,
        use_rating_tags_as_last_tag=False,
        character_tags_first=False,
        always_first_tags=None,
        frequency_tags=args.frequency_tags,
        add_tags_threshold=args.add_tags_threshold,
        remove_parents_tag=args.remove_parents_tag,
        remove_underscore=args.remove_underscore,
        undesired_tags="",
        tag_replacement=None,
        character_tag_expand=False,
        append_tags=False,
        caption_separator=args.caption_separator,
        caption_extension=args.caption_extension,
    )

    output_base = Path(args.output_dir) if args.output_dir else Path(args.train_data_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    all_json_tags: Dict[str, Dict[str, List[str]]] = {}
    tag_freq: Dict[str, int] = {}

    for img_path, cat_dict in merged.items():
        # Convert {category: {tag: conf}} → {category: [(tag, conf)]}
        tags_result: Dict[str, List[Tuple[str, float]]] = {
            cat: sorted(
                [(t, c) for t, c in tags.items()],
                key=lambda x: x[1], reverse=True,
            )
            for cat, tags in cat_dict.items()
        }
        found_tags = assemble_final_tags(tags_result, final_args, parent_to_child_map, tag_freq)

        if not args.only_json:
            img_name = Path(img_path).name
            write_sidecar_caption(
                str(output_base / img_name),
                found_tags,
                caption_extension=args.caption_extension,
                caption_separator=args.caption_separator,
            )

        categorized = assemble_tags_json(
            tags_result,
            add_tags_threshold=args.add_tags_threshold,
            remove_parents_tag=args.remove_parents_tag,
            parent_to_child_map=parent_to_child_map,
        )
        all_json_tags[img_path] = categorized

    write_tags_json(str(output_base), all_json_tags, json_name=args.json_name)

    # ── 6. Print top tag frequencies ──────────────────────────────────
    if tag_freq:
        constants.console.print("\n[yellow]Top tag agreement counts across images:[/yellow]")
        for tag, freq in sorted(tag_freq.items(), key=lambda x: x[1], reverse=True)[:50]:
            constants.console.print(f"  {tag}: {freq} image(s)")

    constants.console.print(
        f"[bold green]Ensemble complete — {len(merged)} image(s) processed with "
        f"{len(all_model_results)}/{len(ENSEMBLE_MODELS)} model(s).[/bold green]"
    )


if __name__ == "__main__":
    main()
