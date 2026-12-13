# Tiny-Edit-Guard

실제 사진의 **아주 작은 영역만 생성형 AI로 편집**된 경우에도 편집 여부와 위치를 탐지하는 파이프라인입니다.
편집 면적이 작아질수록 global representation에서 조작 흔적이 희석되는 문제에 주목하고,
의심스러운 **local patch를 선택적으로 보는(Top-k) 방식**이 Tiny Edit 환경에서 이를 완화하는지 검증합니다.

### Team 엘송

<table>
  <tr>
    <td align="center">
      <img src="docs/members/dayoung.png" width="150" /><br/>
      <b>박다영</b><br/>
      데이터<br/>
      <a href="https://github.com/bydayoung">@bydayoung</a>
    </td>
    <td align="center">
      <img src="docs/members/doyeon.png" width="150" /><br/>
      <b>김도연</b><br/>
      모델 · 학습<br/>
      <a href="https://github.com/DoyeonKim9">@DoyeonKim9</a>
    </td>
    <td align="center">
      <img src="docs/members/seobin.png" width="150" /><br/>
      <b>윤서빈</b><br/>
      모델 · 데모<br/>
      <a href="https://github.com/seobin0224">@seobin0224</a>
    </td>
    <td align="center">
      <img src="docs/members/jiwoo.png" width="150" /><br/>
      <b>위지우</b><br/>
      평가<br/>
      <a href="https://github.com/withya16">@withya16</a>
    </td>
  </tr>
</table>

---

## 프로젝트 목적

단순히 "AI 편집 이미지를 탐지할 수 있는가"가 아니라, 다음 질문에 실험으로 답합니다.

1. **편집 영역이 작아질수록** 기존 global detector의 성능은 실제로 감소하는가?
2. Global Average Pooling 대신 **patch-level evidence**를 쓰면 Tiny Edit 탐지를 개선할 수 있는가?
3. 가장 의심스러운 patch를 고르는 **Top-k Aggregation**이 단순 Patch Average보다 효과적인가?
4. 이 효과가 **unseen generator**와 **JPEG·Resize** 환경에서도 유지되는가?

최종 산출물은 분류에서 끝나지 않고 **편집 확률 → 픽셀 mask → overlay → 영역 추출**까지 제공합니다.

> **핵심 결과 요약** — 탐지(Detection) AUROC는 Patch Top-k 0.660 vs Global CLS 0.658로 **대등**(Bootstrap 95% CI가 0 포함)하고,
> 전체 탐지 1위는 CLS+Mean(0.678)이었습니다. 반면 **영역 추정(Localization)에서는 Patch Top-k가 Dice 0.320으로 모든 비교 모델 중 최고**로,
> 선택적 집계의 이점은 탐지보다 Localization에서 나타났습니다. 자세한 수치는 아래 [실험 결과](#실험-결과) 참고.

---

## 전체 파이프라인

![전체 파이프라인](docs/pipeline.png)

`data_prepare.py`(정제·split) → `preprocess.py`(이미지/마스크 전처리) → `model.py`(Detection+Localization)
→ `train.py`(Global/Patch 학습) → `evaluate.py`(Detection·Localization·Tiny Edit 평가) → `app.py`(예측 시각화)

---

## 데이터셋

TGIF2, CocoGlide, OpenSDID, SAGI-D에서 실제·편집 이미지와 픽셀 단위 마스크를 수집해 통합·검증한 **V4 데이터셋** 기반.
제공 `mask_ratio`가 실제 mask와 불일치함을 확인하여 **`actual_mask_ratio`를 pixel mask에서 재계산**하고,
편집 크기 구간(`edit_size_bin`)과 mask 유효성(`valid_mask`)을 메타데이터에 명시했습니다.
해상도 기반 편향을 줄이기 위해 이미지·마스크 정합성 검증, 비정상 샘플 제외, 동일·유사 원본 검사를 거쳐
해상도만으로 분류한 **Size-only AUROC는 0.5396**(거의 무작위)로 낮춘 뒤 원본 그룹 단위로 분할하였습니다.

| 구분 | 수 |
|---|---|
| 전체 | 8,975 (real 3,110 / edited 5,865) |
| Split | train 5,859 · val 1,521 · test 1,595 |
| Test 구성 | real 484 / edited 1,111 |
| Test 편집크기 bin (edited) | <1% 164 · 1–3% 251 · 3–5% 131 · 5–10% 261 · ≥10% 304 |
| 데이터 출처 | TGIF2 · CocoGlide · OpenSDID · SAGI-D |

> **누수 방지**: 동일 원본에서 생성된 real/edited가 다른 split에 섞이지 않도록 **source 단위 Group Split** 적용
> (split 간 `final_group_id` 교집합 0 검증 완료).
> Test의 약 84%(1,336개)를 차지하는 **TGIF2**의 편집 이미지 988개 중 904개는 **학습에서 제외된 생성기 FLUX.1-schnell**로 제작되어, unseen generator 일반화를 평가하는 축으로 쓰입니다.

---

## 모델

| 모듈 | 역할 |
|---|---|
| `models/backbone.py` | DINOv3 ViT-S/16 — backbone 고정, Attention의 query·value에 **rank 8 LoRA**만 학습. `cls_token` / `patch_tokens` 반환 (patch16 → 512px가 32×32 grid, 최대 1,024개 384차원 패치) |
| `models/global_baseline.py` | CLS / Global Average Pooling / CLS+Mean 분류 (비교 기준) |
| `models/segformer_baseline.py` | Localization 비교용 SegFormer-B0 |
| `models/patch_head.py` | patch별 edit score · Patch Average / **Top-k Aggregation** (선택 비율 r=0.02) |
| `models/mask_decoder.py` | DINOv3 3·6·9·12 레이어 융합 공간 특징(32×32) → pixel mask(512×512) |
| `models/patchguard.py` | **제안 모델** — 분류 + Localization 동시 출력 |
| `losses.py` | BCE(분류) + Dice(mask) + patch supervision (λ_mask=1.0, λ_patch=0.2; Global 계열은 0) |

동일 backbone에서 **aggregation만 바꿔** `Global Average → Patch Average → Patch Top-k`를 비교하여,
성능 변화가 어디서 발생하는지 통제된 조건에서 검증합니다.

---

## 평가 방법

측정 대상은 "모델이 편집을 얼마나 잘 가려내는가"이며, 핵심은 **편집 크기 구간별 성능 분해**입니다.

| 구분 | 지표 |
|---|---|
| Image-level (Detection) | AUROC · AUPRC (+ paired Bootstrap 95% CI) |
| Pixel-level (Localization) | per-image Dice · IoU (이진화 임계값 0.5) |
| 분해 축 | `edit_size_bin`(<1%→≥10%) · 데이터셋별(TGIF2 / 그 외) 일반화 |

**학습 설정 (모든 모델 동일 조건)**
- 입력 512×512 · **Batch Size 8** · **10 Epoch** · Seed 0
- Learning Rate 0.001 (LoRA 0.0002) · DINOv3 backbone 고정 + **rank 8 LoRA**(query·value)만 학습
- Patch Top-k 선택 비율 **r=0.02** · 손실 가중치 λ_mask=1.0, λ_patch=0.2
- 증강: 좌우 반전 · JPEG 압축 · 블러, 원본-편집 쌍 단위 배치
- 체크포인트는 **Validation AUROC**로 선정

**평가 프로토콜 (코드로 강제)**
- threshold는 **validation에서 선정** → test에 적용만 (test에서 선정 금지)
- 구간별 AUROC = "해당 구간 edited vs 전체 real(484개)"
- Localization은 `label==1 & valid_mask==True`에서만, per-image 계산 후 평균
- **Test 개봉은 모델 동결 후 1회** — `evaluate.py` 기본값이 `val` 채점이라 실수로 test를 볼 수 없음
- 지표 계산 회귀는 **GitHub Actions smoke 테스트**가 매 PR 자동 검증

---

## 실험 결과

### 전체 Test 성능 (n=1,595)

| Model | AUROC | AUPRC | Dice | IoU |
|---|---|---|---|---|
| Global CLS | 0.658 | 0.803 | – | – |
| **CLS+Mean** | **0.678** | **0.831** | – | – |
| Patch Avg | 0.659 | 0.818 | 0.291 | 0.221 |
| **Patch Top-k** (제안) | 0.660 | 0.815 | **0.320** | **0.243** |
| SegFormer | 0.568 | 0.751 | 0.084 | 0.056 |

- **탐지(Detection)**: Patch Top-k(0.660)는 Global CLS(0.658)와 **대등**. 두 모델 AUROC 차이의 paired Bootstrap(2,000회) 95% CI는 **[−0.029, +0.031]로 0을 포함**. 전체 탐지 1위는 **CLS+Mean(0.678 / 0.831)**.
- **영역 추정(Localization)**: Patch Top-k가 **Dice 0.320 / IoU 0.243**으로 모든 비교 모델 중 최고(Patch Avg 0.291 포함). 단, SegFormer는 분류 AUROC로 체크포인트를 고정해 분할 성능이 최적이 아닐 수 있어 우열 단정은 보류.

### 편집 영역 크기별 Test AUROC

![편집 면적별 Test AUROC](docs/auroc_by_bin.png)

| edit_size_bin (edited n) | Global CLS | Patch Top-k | 차이 |
|---|---|---|---|
| <1% (164) | 0.619 | 0.610 | −0.009 |
| 1–3% (251) | 0.602 | 0.607 | +0.005 |
| 3–5% (131) | 0.659 | 0.671 | +0.012 |
| 5–10% (261) | 0.654 | 0.681 | +0.027 |
| ≥10% (304) | 0.728 | 0.707 | −0.021 |

Patch Top-k는 **중간 크기(1–10%) 편집에서 우위**, <1%·≥10%에서는 열세. (실제 이미지 484개는 전 구간 공통)

### Validation과 Test의 차이 (1% 미만 편집 AUROC)

| Model | Val | Test |
|---|---|---|
| Global CLS | 0.654 | 0.619 |
| CLS+Mean | 0.671 | 0.580 |
| Patch Avg | 0.679 | 0.629 |
| **Patch Top-k** | **0.713** | 0.610 |

Validation 1% 미만에서는 국소 점수 활용을 강화할수록 AUROC가 0.654→0.713으로 증가(전체 Val은 Top-k가 Global 대비 +0.048)했으나,
**이 향상은 Test에서 재현되지 않았다.** 해당 Val 구간 편집 샘플이 112개로 적어 일반화된 개선으로 보기 어렵다.

### 데이터셋별 일반화 · 재현성

- **일반화**: Patch Top-k AUROC는 TGIF2에서 **0.619**, 그 외 데이터에서 **0.762**. (TGIF2는 학습 제외 생성기 FLUX.1-schnell 비중이 큼)
- **재현성**: Batch 16·동일 Seed로 Patch Top-k를 두 번 학습 → Val AUROC 0.8110 / 0.8108 (최대 차이 0.0002). 레이블을 무작위로 섞어 재학습하면 0.81→0.50으로 떨어져, 편집 특징을 학습했음을 확인.

> **한계**: 상위 2%(≈20개) 패치 집계는 ~10개 패치에 해당하는 1% 미만 편집에서 정상 패치를 함께 포함해 신호를 희석할 수 있음. 학습 중 과적합 관찰, 단일 Seed 평가, 동일 원본 Tile 간 상관으로 Bootstrap CI가 불확실성을 과소평가할 수 있으며 원본 이미지 단위 평가는 미수행.

---

## 웹 데모

> 🔗 **Live Demo**: [tiny-edit-web.vercel.app](https://tiny-edit-web.vercel.app/) (Vercel 서버리스 · ONNX Runtime · CPU 추론)

![웹 데모](docs/demo.png)

이미지를 업로드하면 **AI 편집 여부·편집 확률·편집 영역 비율**을 판정하고,
**예측 마스크 · 원본 Overlay · 편집 영역 확대 크롭**을 함께 보여줍니다.
위 예시는 건물 첨탑만 0.8% 편집된 Tiny Edit 사례로, 작은 편집 영역도 탐지·시각화합니다.
배포는 `best.pt`를 `export_onnx.py`로 ONNX(약 90MB)로 변환해 Vercel에 올리고, Flask(`app.py`)가 첫 요청 시 모델을 로드하는 구조입니다.

```bash
python3 app.py     # 로컬 실행: Flask 서버 → 브라우저에서 이미지 업로드
```

### 링크
- **Repository**: https://github.com/bydayoung/Tiny-Edit-Guard
- **Live Demo**: https://tiny-edit-web.vercel.app/
- **Dataset**: https://huggingface.co/datasets/pdyoung/TinyEdit-Guard-Dataset

---

## 디렉토리 구조

```
Tiny-Edit-Guard/
├── data/
│   ├── 13_preprocess_images.py      # 원본 → 512 리사이즈, images/masks 저장
│   ├── 14_build_dataloader.py       # split별 DataLoader (로컬 processed)
│   ├── dataloader_hf.py             # HF Dataset 로더
│   ├── 15_final_validation.py       # image-mask 무결성 검증
│   └── final_split_metadata.csv     # id·label·method·actual_mask_ratio·edit_size_bin·valid_mask·split
│
├── models/
│   ├── backbone.py                  # DINOv3 ViT-S/16 (+ rank8 LoRA)
│   ├── global_baseline.py           # Global/CLS/Mean 분류 baseline
│   ├── segformer_baseline.py        # Localization baseline
│   ├── patch_head.py                # patch score · Top-k aggregation (r=0.02)
│   ├── mask_decoder.py              # 3·6·9·12 layer fusion → pixel mask
│   └── patchguard.py                # 제안 모델 (분류 + localization)
│
├── losses.py                        # BCE + Dice + patch supervision
├── trainer.py                       # optimizer·AMP·checkpoint·validation·export_predictions()
├── train.py / train_hf.py           # 학습 실행 엔트리 (학습 후 preds_val/test.csv 자동 저장)
│
├── evals/                           # 평가 파이프라인
│   ├── predict.py                   # best.pt → 샘플별 예측 + latency/GPU 측정 (선택 경로)
│   ├── metrics.py                   # 지표 단일 모듈 (threshold·bootstrap CI)
│   ├── evaluate.py                  # 구간별/데이터셋별 Detection+Localization · MLflow 자동 기록
│   ├── aggregate_seeds.py           # multi-seed mean±std (선택)
│   ├── plot_curves.py               # 구간별 AUROC 곡선 (+CI 음영)
│   └── tests/                       # smoke 회귀 테스트 (.github/workflows/evals-smoke.yml)
│
├── app.py + static/ + templates/    # Flask 웹 데모 (업로드 → 판별·mask·overlay)
└── requirements.txt
```

---

## 실행

```bash
pip install -r requirements.txt

# 1) 학습 (GPU) — 끝나면 preds_val.csv / preds_test.csv 자동 생성
python3 train.py                       # 또는 train_hf.py (HF Dataset)

# 2) 채점 (CPU, 몇 초) — MLflow 자동 기록
python3 evals/evaluate.py --trainer-csv preds_val.csv
#    최종(모델 동결 후 1회)만 test 개봉:
python3 evals/evaluate.py --trainer-csv preds_test.csv --val-csv preds_val.csv --eval-split test

# 3) 구간별 AUROC 곡선 (모델 비교)
python3 evals/plot_curves.py results/*__test__detection.csv --out evals/results/curve.png

# 4) 웹 데모
python3 app.py
```

지원 모델: `global` · `global_mean` · `segformer` · `patchguard_avg` · `patchguard_topk`
