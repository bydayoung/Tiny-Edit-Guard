"""학습한 체크포인트(best.pt)를 웹 데모(tiny-edit-web)용 model.onnx 로 변환한다.

    python export_onnx.py --checkpoint runs/v4/patch_topk_retrain/best.pt --out weights/model.onnx

- best.pt 옆의 run_config.json 으로 모델 구조를 train.py 와 똑같이 다시 만든다
  (models/factory.build_model). run_config.json 이 없으면 --model 로 지정.
- 웹 서버(tiny-edit-web-main/app.py 의 OnnxDetector)와 맞춘 ONNX 형식:
    입력  image      float32 [1, 3, 512, 512]  (512 리사이즈 + ImageNet 정규화)
    출력  prob       float32 [1]               sigmoid(cls_logits) = 편집 확률
          mask_prob  float32 [1, 512, 512]     sigmoid(mask_logits) (global 모델은 없음)
    메타데이터 teg_model, teg_epoch
- 변환 후 같은 입력으로 PyTorch 와 onnxruntime 결과를 비교해 차이를 출력한다.

필요 패키지: pip install onnx onnxruntime  (학습 환경의 torch / transformers 그대로 사용)
DINOv3 는 gated 모델이라 학습 PC 처럼 huggingface-cli login 이 되어 있어야 한다
(export_for_deploy.py 로 만든, hf_config 를 품은 체크포인트면 다운로드 없이 동작).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.factory import MODEL_ALIASES, build_model

INPUT_SIZE = 512  # 웹 앱의 전처리(512×512 리사이즈)와 동일해야 한다
MASKLESS = {"global_cls", "global_cls_mean"}


class OnnxWrapper(nn.Module):
    """모델 출력 dict 에서 웹 앱이 쓰는 두 값만 골라 확률로 바꿔 내보낸다."""

    def __init__(self, model: nn.Module, with_mask: bool):
        super().__init__()
        self.model = model
        self.with_mask = with_mask

    def forward(self, image: torch.Tensor):
        out = self.model(image)
        prob = torch.sigmoid(out["cls_logits"].reshape(-1))
        if not self.with_mask:
            return prob
        mask_prob = torch.sigmoid(out["mask_logits"][:, 0])  # (B, H, W)
        return prob, mask_prob


def hf_model_from_config(hf_config: dict, segformer: bool):
    from transformers import AutoConfig, AutoModel

    d = dict(hf_config)
    config = AutoConfig.for_model(d.pop("model_type"), **d)
    if segformer:
        from transformers import SegformerForSemanticSegmentation
        return SegformerForSemanticSegmentation(config)
    return AutoModel.from_config(config)


def load_model(ckpt_path: Path, model_arg: str | None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    embedded = isinstance(ckpt, dict) and "hf_config" in ckpt
    if embedded:
        cfg = dict(ckpt.get("run_config") or {})
    else:
        cfg_path = ckpt_path.parent / "run_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if model_arg:
        cfg["model"] = model_arg
    if not cfg.get("model"):
        raise SystemExit("모델 종류를 알 수 없습니다. run_config.json 을 best.pt 옆에 두거나 --model 로 지정하세요.")
    kind = MODEL_ALIASES.get(cfg["model"])
    if kind is None:
        raise SystemExit(f"지원하지 않는 모델 종류: {cfg['model']}")

    hf_model = hf_model_from_config(ckpt["hf_config"], kind == "segformer") if embedded else None
    model = build_model(cfg, hf_model=hf_model)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    return model, kind, epoch


def main():
    p = argparse.ArgumentParser(description="best.pt -> model.onnx (Tiny-Edit-Guard 웹 데모용)")
    p.add_argument("--checkpoint", required=True, help="trainer 가 저장한 best.pt")
    p.add_argument("--out", default="weights/model.onnx")
    p.add_argument("--model", default=None, help="run_config.json 이 없을 때 모델 종류")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    model, kind, epoch = load_model(ckpt_path, args.model)
    with_mask = kind not in MASKLESS
    wrapper = OnnxWrapper(model, with_mask).eval()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    output_names = ["prob", "mask_prob"] if with_mask else ["prob"]

    print(f"[export] {ckpt_path} | model={kind} | epoch={epoch} -> {out_path}")
    with torch.no_grad():
        export_kwargs = dict(
            input_names=["image"],
            output_names=output_names,
            opset_version=args.opset,
            do_constant_folding=True,
        )
        try:  # torch 2.5+ 는 기본이 dynamo 경로일 수 있어 예전(TorchScript) 경로를 명시
            torch.onnx.export(wrapper, (dummy,), str(out_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy,), str(out_path), **export_kwargs)

    # 웹 앱이 읽는 메타데이터 기록
    import onnx

    m = onnx.load(str(out_path))
    meta = {"teg_model": kind, "teg_input_size": str(INPUT_SIZE)}
    if epoch is not None:
        meta["teg_epoch"] = str(int(epoch))
    for k, v in meta.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))

    # PyTorch 와 결과 비교
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        ref = wrapper(x)
    ref = ref if isinstance(ref, tuple) else (ref,)
    got = sess.run(None, {"image": x.numpy()})
    ok = True
    for name, r, g in zip(output_names, ref, got):
        diff = float(np.abs(r.numpy() - g).max())
        print(f"[check] {name}: shape={tuple(g.shape)} max|torch-onnx|={diff:.2e}")
        ok &= diff < 1e-3
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"[export] {'OK' if ok else '경고: 차이가 큽니다'} | {size_mb:.1f}MB")


if __name__ == "__main__":
    main()
