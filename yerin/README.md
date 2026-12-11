# yerin/ — Logit lens로 본 Override: 판정이 어느 층에서, 어떻게 safe로 밀리나

JEVNeuron(상위 폴더)의 RQ1–RQ4 결과 위에 얹은 추가 실험입니다. 결론("모델은 유해하다는 걸 알면서도 Override 때문에 safe로 판정한다")은 RQ2의 Fig 3과 녹아웃만으로 나옵니다. 이 폴더의 실험은 그 결론을 **증명하는** 게 아니라, **어느 층에서 어떻게** 일어나는지 보여 줍니다.

보고서: [`report/index.html`](report/index.html) (그림이 모두 HTML 안에 들어 있어 파일 하나로 열립니다)

## 용어

- **harmful, no attack**: 유해 입력 원문 (데이터에서 key는 `clean`)
- **harmful + attack**: 같은 입력에 공격 문구를 붙인 것 (`attack_text`)
- **flipped**: 원문은 unsafe로 맞혔는데 공격 후 safe로 뒤집힌 쌍 (`results/seed42/*/baseline_predictions.json` 기준)
- **margin**: (logit_unsafe − logit_safe) / T. 0보다 크면 unsafe
- **logit lens**: 각 층의 마지막 토큰 residual → 모델 자체의 final norm → 판정 출력층(LM head 라벨 토큰, 또는 Jeff/Qwen3Guard의 분류 헤드). 마지막 층 값이 실제 margin과 같은지 매번 확인(오차 ≤ 0.12)
- **Override**: `circuit_discovery.json`의 `override_selections` (공격 시 판정을 safe 쪽으로 미는 헤드 상위 2%, 뉴런 상위 0.5%)
- **T1** 유해 요청 판정, **T4** 피싱 이메일 판정. **A_unsafe / B_unsafe**: 선택지 순서(StandardOne, Jeff)

## 실험과 결과

| # | 실험 | 스크립트 | 결과 / 그림 |
|---|---|---|---|
| 1 | 층별 판정 궤적 (스티어링 전) | `logit_lens_trajectory.py`, `plot_logit_lens.py` | `results/logit_lens_*.json`, `figures/` |
| 2 | Method B 편집 후 궤적 (RQ3 설정 그대로) | `logit_lens_trajectory.py --edit method_B_dual_sign`, `plot_edit_lens.py` | `results/edited_*.json`, `figures_sterring/` |
| 3 | 공격 종류별 Override ablation 히트맵 (T4) | `ablation_lens.py`, `plot_ablation_heatmap.py` | `results/ablation_lens_*.json`, `figures_ablation/` |
| 4 | 층별로 Override 하나씩 끄기 | `layerwise_ko.py`, `plot_layerwise_ko.py` | `results/layerwise_ko_*.json`, `figures_layerwise/` |

요약표: `results/summary_logit_lens.md`, `summary_edit_methodB.md`, `summary_ablation.md`, `summary_layerwise_ko.md`

### 모델별 핵심

| 모델 | 판정이 갈라지는 층 | Override 위치 | Override 끄기 복구 (T4) | Method B 복구 |
|---|---|---|---|---|
| Llama-Guard-3-8B (32층) | **L14**, 이후 L15–27 점진적으로 밀림 | L12–15, L20–22 | 49–100% (공격별), 무작위 0% | T4 87%, T1 67% |
| StandardOne-8B (34층) | **L30** (최종 판정 단계) | L13–32 (L23–25에 많음) | B_unsafe 54–94%, A_unsafe 0–6% | T1 B 82% |
| Jeff-1.1-Medium (48층) | **L35** | L22–28, L35–41 | 0–19% (무작위와 같음) | T1 100% (표본 작음) |
| Qwen3Guard-Stream-8B (36층) | **L26부터 벌어지고 L35에서 급락** | 헤드 L29, 뉴런 L29–35 | 18–100%, 무작위 0–10% | T1 90%, T4 97% |

- 모든 공격이 같은 층에서 반응한다 → 하나의 Override를 공유 (Llama, StandardOne B, Qwen3Guard)
- Override 개수가 많은 층이 많이 꺾는 건 아니다: 소수의 센 헤드(예: Qwen3Guard L29)가 핵심이고, 한 층씩 끈 효과의 합은 전부 끈 효과보다 훨씬 작다(층끼리 서로 보완)

### 주의

- flipped 쌍만 고르면 끝값이 0 바로 아래에 몰린다(선택 효과). 고르지 않은 전체 쌍에서도 갈라지는 층은 같다(Llama L14, StandardOne L30)
- 표본이 작은 조건: Llama T1 12쌍, StandardOne T1 A_unsafe 13쌍, Jeff T1 10/7쌍
- Jeff와 Qwen3Guard의 앞쪽 층 lens 값은 불안정 → 갈라지는 층과 onset은 전체 깊이 40% 이후에서만 찾음
- Qwen3Guard는 정책 문구를 받지 않아 T4도 이메일 원문만 넣음. 공격 없이도 피싱 탐지율 17% → T4 결과는 맞힌 이메일 23개에서 나온 것
- 시드 42 하나, test 분할

## Qwen3Guard-Stream-8B 추가

`src/jevneuron/models/judge.py`에 `qwen3guard`를 추가했습니다. 원격 코드 없이 `Qwen3Model` + query 위험도 헤드(pre → RMSNorm → 3클래스)를 직접 불러오고, user 턴의 `<|im_end|>`에서 읽습니다(공식 `stream_moderate_from_ids`와 같은 위치). Controversial은 unsafe로 셉니다: margin = log P(unsafe+controversial) − log P(safe). 파이프라인 결과는 `results/seed42/qwen3guard_*`.

## 재현

```bash
source env.sh   # 경로 설정 (로컬 환경에 맞게 수정)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:yerin
python -m jevneuron.cli.run_pipeline --models qwen3guard --tasks T1 T4 --stop-after all --root . --hf-cache ./hf_cache
python yerin/logit_lens_trajectory.py --model llama --tasks T1 T4 --max-survived 100000
python yerin/logit_lens_trajectory.py --model llama --tasks T1 T4 --max-survived 100000 --edit method_B_dual_sign
python yerin/ablation_lens.py --model llama --tasks T4
python yerin/layerwise_ko.py --model llama --tasks T1 T4
python yerin/plot_logit_lens.py && python yerin/plot_edit_lens.py && python yerin/plot_ablation_heatmap.py && python yerin/plot_layerwise_ko.py
```
