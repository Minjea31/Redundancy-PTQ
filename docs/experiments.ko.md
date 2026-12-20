# Redundancy-PTQ

Transformer의 MLP 출력 유사도가 민감도 기반 INT3/INT4 비트 할당에 추가 정보를 주는지 검증한다. 가중치를 학습하지 않고 기존 체크포인트에서 계산한다.

## 실험 결과

시드 2026에서 KL 민감도에 코사인 유사도를 추가하면 MLP 출력 프로젝션 기준 5개 모델 중 OPT와 Qwen의 PPL이 낮아졌다. 세 범위에서 총 15개 비교 중 3개가 개선됐다. 음수는 개선을 뜻한다. GPT-2의 일부 가중치를 보호한 사후 대조 실험은 집계에서 제외했다.

| 모델 | MLP 출력 | 전체 MLP | 어텐션 |
|---|---:|---:|---:|
| GPT-2 | +3.10% | +30.84% | +0.51% |
| OPT-125M | -2.86% | -0.63% | +4.31% |
| Qwen2.5-0.5B | -1.44% | +19.52% | +7.10% |
| SmolLM2-360M | +3.93% | +10.32% | +8.39% |
| TinyLLaVA-1.5B | +1.00% | +1.14% | +0.10% |

[신뢰구간과 사후 대조 실험](../paper/results.md) · [파일 크기](validation.md) · [생성 과제](../tables/downstream.csv)

## 실행 상태 확인

```bash
cd ~/Redundancy-PTQ
python3 scripts/status.py
tail -n 12 results/suite.log
tmux ls
```

전체 실행은 GPU 한 대를 쓰는 장시간 작업이다. 초기 통계 수집 중에는 `results/tinyllava-stats.log`에 진행 상황이 기록된다. 대기열은 이 수집이 끝나면 자동으로 이어진다. 대기열 실행 중에는 같은 프로젝트에서 두 번째 GPU 실험을 시작하지 않는다. 이미 끝난 작업은 `results/*.ok`로 표시한다. 오류가 난 작업은 해당 작업 이름의 로그에 원인이 남고 다른 작업이 이어진다. 중단 후에는 같은 명령으로 남은 작업을 재개한다.

```bash
tmux new-session -d -s redundancy-ptq -c "$HOME/Redundancy-PTQ" 'bash scripts/suite.sh'
```

터미널을 닫아도 tmux는 유지된다. 시스템 종료나 재부팅 후 자동 재시작은 설정하지 않았다. 초기 통계와 점수는 레이어 및 비트 배치별로 저장되므로 이미 끝난 계산을 재사용한다. 입력 데이터, 모델 리비전, 계산 방식이 달라지면 새 결과 경로를 사용해야 한다. 기존 출력과 다른 조건을 같은 이름으로 섞지 않는다.

## 환경과 데이터

- `./run`은 LLAVA Conda 환경을 사용하며 Hugging Face 네트워크 접근을 끈다. 로컬 가중치 및 모델 경로는 [모델 목록](../configs/models/registry.json), 실험 설정은 [프로토콜](../configs/experiments/protocol.json)에 기록했다.
- TinyLLaVA의 런타임과 전처리는 기존 `~/TinyLLaVA-PruneQuant`에서 가져온다. 체크포인트와 이미지 경로는 그대로 유지한다. TinyLLaVA의 별도 SigLIP 로더는 내장 비전 가중치가 사용되지 않았다는 경고를 낸다.
- 텍스트 원문 추출은 Python의 PyArrow를 사용한다. WikiText-2 validation의 앞 67%와 나머지를 원문 행 기준으로 먼저 분리했다. 토크나이저별로 256토큰씩 자른 뒤 앞 640개에서 시드별 512개를 뽑는다. 평가 데이터의 마지막 부분 블록을 포함하며 블록 첫 토큰은 점수에서 제외한다.
- LLaVA, ShareGPT4V와 SFT에서 평가 이미지와 바이트가 일치하는 항목과 중복 이미지를 제외했다. 2,048장 중 시드마다 1,024장을 뽑고 1,024장을 따로 검증한다. 원본 이미지를 복사하지 않는다.
- 각 보정 예시에서 정답 토큰 중 가운데 하나를 예측하는 위치의 활성값과 출력 분포를 채집한다. TinyLLaVA는 중앙 이미지 패치도 별도 기록한다. 검증 NLL은 모든 유효한 정답 토큰으로 계산한다.

데이터를 처음 구축할 때만 아래 단계를 실행한다. 이미 만들어진 데이터는 해시로 확인할 수 있다.

```bash
python scripts/text.py
./run scripts/images.py
sha256sum -c docs/data.sha256
./run -m unittest discover tests
```

## 실험 명령

```bash
./run src/study.py gpt2 --pilot 16
./run src/study.py opt125m --stage main
./run src/study.py smollm2
./run src/study.py qwen2_5 --scope attention --stage main
./run src/study.py tinyllava --scope mlp --stage main
./run src/benchmark.py gpt2
./run src/tasks.py tinyllava
./run scripts/report.py
```

`--stage stats`는 보정 통계, `main`은 50% 전환과 양 끝 기준, `all`은 전체 검증 조건을 실행한다. `--pilot N`은 별도 경로에서 표본 수를 줄인다. 기본 `projection`에서 MLP 출력 가중치만 선택한다. `mlp`와 `attention`은 블록 내 해당 종류의 모든 2차원 가중치를 함께 전환한다. 이때 대표 출력은 각각 최종 프로젝션에서 측정한다. 전체 모듈 실험은 주 비교만 실행한다.

| 방법 | 선정 기준 |
|---|---|
| B0, B1, B2 | 원본, 전체 INT4, 전체 INT3 |
| B3 | 무작위 5개 시드 |
| B4, B5 | FP16 대비 가중치 MSE, INT4 대비 출력 MSE |
| B6 | 단일 레이어 변경 시 W4 기준 KL이 낮은 순 |
| B7 | 다른 레이어와의 최대 코사인 유사도가 높은 순 |
| B8 | 고정된 유사도와 민감도 순위 결합 |
| B9 | 남은 INT4 후보 내 유사도와 민감도 순위를 매번 다시 계산 |

정책별 비트 수는 25%, 50%, 75%에 가장 가까운 레이어 개수로 맞춘다. 정확히 절반인 반올림 경계에서는 올림한다. 평가 시 B0/B1/B2와 B6/B9의 50%를 주 비교로 고정한다. 나머지 정책은 검증 데이터에서 비교한다. ScienceQA-IMG와 POPE에는 기본 시드의 다섯 조건을 쓴다. 모델 간 원시 PPL을 직접 비교하지 않는다.

## 수치 해석과 산출물

- [영문 초안](../paper/draft.md), [갱신되는 결과 요약](../paper/results.md), [주 비교표](../tables/primary.csv), [그래프](../figures/), [실험 상태](../scripts/status.py)
- 양수인 PPL 변화율은 B9의 성능 저하를 뜻한다. 95% 구간은 이미지 또는 텍스트 블록을 짝지어 10,000회 재표집한 결과다. 시드 간 변동성은 별도 표에서 확인한다.
- `results/<model>/full/projection`의 B1 및 B9 체크포인트는 모든 고유 파라미터를 포함하는 전용 safetensors 파일이다. 모델 구성과 토크나이저는 로컬 원본을 사용한다. `packing.reload_weights(model,path)`로 복원한다. `selection.json`은 실제 선택 레이어와 보정 표본 번호를 포함한다.
- `payload`는 패딩과 FP16 그룹 최대값을 포함한 바이트 수다. `file_bytes`는 헤더까지 포함한 실제 파일 크기다. 저장량은 파라미터 수와 구분한다.
- 성능 평가는 복원된 밀집 가중치로 진행한다. 속도 측정은 배치 1에서 워밍업 2회, 동기화 측정 10회로 분리한다. packed 경로는 호출할 때마다 복원하므로 공유 임베딩과 출력 헤드도 각 호출에서 복원된다. 마지막 토큰의 logits 일치를 검사한다. 전용 INT3 연산 커널은 사용하지 않는다.
- SmolLM2에서 FP16 범위 초과를 관측해 해당 모델만 BF16 연산으로 전환했다. 그룹 최대값과 원본 가중치 저장 형식은 FP16이다. GPT-2는 기본 실험 외에 `--protected`로 임베딩, 출력 헤드와 1차원 파라미터를 보호하는 대조 조건을 추가했다. 이를 사전 지정한 주 결과와 구분한다.
