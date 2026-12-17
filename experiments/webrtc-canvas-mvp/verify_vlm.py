"""用浏览器实测导出的画布帧验证真实权重的增量与全量前向。此路径不参与游戏。"""
import argparse
import copy
import json
from pathlib import Path

from PIL import Image
import torch

from continuous_vlm import VisionModel
from vlm2048 import VLMPlayer, LABELS


@torch.inference_mode()
def verify(folder):
    root = Path(__file__).resolve().parents[2]
    engine = VisionModel(root / ".runtime" / "Qwen3-VL-2B-Instruct")
    player = VLMPlayer(engine)
    stream, choices = player.stream, player.choices
    images = []
    for filename in ["frame-0.png", "frame-5.png", "frame-15.png", "frame-final.png"]:
        if (folder / filename).is_file():
            with Image.open(folder / filename) as source:
                images.append(source.convert("RGB").resize((256, 256)))
    if len(images) < 3:
        raise ValueError("请先用 bench2048.py --vlm --steps 20 或更多步保存画面")
    calls, rows = [], []
    for i, image in enumerate(images):
        def capture(model, args, kwargs):
            assert kwargs["past_key_values"] is stream.cache
            calls.append(kwargs)

        with engine.model.register_forward_pre_hook(capture, with_kwargs=True):
            action, row = stream.choose(image, "下一步？", choices)
        # 最后一次调用写入回答。对照在选择动作前执行，所以只拼接到倒数第二次调用。
        segments = calls[:-1]
        ids = torch.cat([c["input_ids"] for c in segments], dim=1)
        visual = {k: torch.cat([c[k] for c in segments if k in c])
                  for k in ("image_grid_thw", "pixel_values")}
        positions, _ = engine.model.model.get_rope_index(ids, image_grid_thw=visual["image_grid_thw"])
        assert torch.equal(positions, torch.cat([c["position_ids"] for c in segments], dim=2))
        assert calls[-1]["input_ids"][0, 0].item() == choices[action]
        full = engine.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            **visual, use_cache=False, logits_to_keep=1)
        reference = full.logits[0, -1, choices].float().cpu()
        scores = torch.tensor(row["logits"])
        err = float((scores - reference).abs().max())
        rows.append(dict(kv=row["after"], positions_equal=True, incremental=LABELS[action],
                         full=LABELS[int(reference.argmax())], max_delta=err))
        if i == 0:
            first_cache = copy.deepcopy(stream.cache)
            first_position = stream.next_position
    # 固定相同的第一轮缓存，仅替换下一张图，不重算前缀。
    contrast = []
    for image in images:
        stream.cache = copy.deepcopy(first_cache)
        stream.next_position = first_position
        tokens, visual = engine.image_turn(image, "下一步？")
        scores = stream.append(tokens, visual)[choices].float().cpu()
        contrast.append(dict(action=LABELS[int(scores.argmax())], logits=scores.tolist()))
    assert len({tuple(r["logits"]) for r in contrast}) > 1
    return dict(model=player.metrics["name"], device=engine.name, comparison=rows,
                same_cache_different_images=contrast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = verify(folder)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    (folder / "kv-check.json").write_text(report, encoding="utf-8")
    print(report)
