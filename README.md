# BC5CDR 의료 개체명 인식

영문 의생명 문헌에서 화학물질(Chemical)과 질병(Disease)의 시작·끝 위치와 유형을 찾는다. 같은 30개 정보원의 약한 라벨로 학습한 HMM·CHMM 세 모델을 비교했다. 검증 문헌에서 선택한 모델 B는 테스트 문헌 500편에서 개체 F1 **86.32%**를 기록했다. [최종 보고서 PDF](report.pdf) · [구현 변경과 역할](changes.md)

## 모델과 실험 조건

| 모델 | 태그 전이 확률 | 정보원별 방출 확률 | 검증 F1 | 테스트 정밀도 | 테스트 재현율 | 테스트 F1 | 테스트 OOV F1 |
|---|---|---|---:|---:|---:|---:|---:|
| A · HMM | 모든 위치에서 공유 | 모든 위치에서 공유 | 76.24 | 91.80 | 62.28 | 74.21 | 69.11 |
| **B · CHMM** | 토큰의 SciBERT 문맥에 따라 계산 | 모든 위치에서 공유 | **87.57** | **91.58** | **81.63** | **86.32** | **77.20** |
| C · CHMM | 토큰의 SciBERT 문맥에 따라 계산 | 토큰의 SciBERT 문맥에 따라 계산 | 83.08 | 91.86 | 73.39 | 81.59 | 74.77 |

수치는 백분율이다. 문헌에서 개체의 시작 위치·끝 위치·유형이 모두 정답과 같아야 정탐으로 집계하는 micro-F1을 사용했다. 자체 훈련 어휘에 없는 토큰이 하나라도 포함되면 OOV 개체다. 별도로 훈련 정답에서 구축한 사전 매칭의 테스트 F1은 어휘 제한 사전 63.15%, 전체 표제어 사전 66.55%였다. [검증 비교표](results/valid_comparison.csv) · [테스트 비교표](results/test_comparison.csv) · [모델별 정량 평가](results/test_metrics.json) · [사전 기준선 결과](results/dictionary_baseline.json)

A는 훈련 문헌의 약한 라벨로 초기화한 뒤 EM을 10회 수행했다. B와 C는 고정된 SciBERT의 마지막 층에서 단어별 첫 서브워드 벡터를 사용했다. 두 모델은 CPU, seed 42, 초기화 학습 5회, 본 학습 20회, 배치 크기 8, Adam 학습률 0.001을 공유한다. 아래 명령은 제출용 설정 파일을 읽어 분할 리비전, 학습 조건과 시드를 CLI에 전달한다. 실제 실행값·체크포인트 식별값은 학습 로그와 선택 기록에 있다. [재학습 설정](config/experiment.psd1) · [CLI 옵션](main.py) · [B 학습 기록](results/train_B.json) · [C 학습 기록](results/train_C.json) · [검증 모델 선택](results/selection.json)

## 1. 저장소·데이터·실행 환경 준비

아래 명령은 Windows PowerShell 기준이다. Git과 64비트 Python 3.13을 준비한다. 신규 입력의 외부 규칙 실행에는 추가로 64비트 Python 3.9를 사용한다. 처음 내려받을 때는 인터넷 연결이 필요하다. 원하는 상위 폴더에서 시작한다.

```powershell
git clone https://github.com/leehhm/Natural-Language.git
Set-Location -LiteralPath .\Natural-Language
git clone --config core.autocrlf=true https://github.com/Yinghao-Li/CHMM-ALT.git ..\CHMM-ALT
$cfg = Import-PowerShellDataFile .\config\experiment.psd1
git -C ..\CHMM-ALT checkout --detach $cfg.DataRevision
```

데이터는 CHMM-ALT 공개 배포본의 data/BC5CDR 폴더에 있다. 원래의 문헌 단위 분할(훈련 500편, 검증 500편, 테스트 500편)과 원래 토큰·개체 범위를 보존한다. 입력은 meta.json의 전체 정보원 30개 순서를 따른다. [데이터와 라벨 배포본](https://github.com/Yinghao-Li/CHMM-ALT/tree/b6a5c90344531c9c335f0d4346cd9fb6d7f9642e/data/BC5CDR)

모델 실행 환경은 Python 3.13.7, NumPy 2.3.2, PyTorch 2.13.0+cpu, Transformers 4.57.6, Tokenizers 0.22.2, Matplotlib 3.10.8 기준이다. 아래 설치 명령은 CPU용 PyTorch 배포본을 먼저 설치하고 CHMM용 의존성 목록을 읽는다. requirements-chmm.txt가 기본 requirements.txt를 포함한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-chmm.txt "numpy==2.3.2" "matplotlib==3.10.8"
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
```

아래 섹션은 같은 PowerShell 세션에서 실행한다. 세션을 다시 열었다면 저장소 루트에서 모델용 Python을 지정하는 마지막 줄과 설정 로딩 명령 `$cfg = Import-PowerShellDataFile .\config\experiment.psd1`을 다시 실행한다.

## 2. 전처리와 훈련 전용 어휘

```powershell
& $py main.py inspect
& $py main.py --revision $cfg.DataRevision prepare
& $py main.py vocab
```

prepare는 빈 토큰, 범위를 벗어난 라벨, 한 정보원 내부에서 겹치는 개체 범위를 검사하고 data/processed/에 문헌당 한 줄의 JSONL을 저장한다. 각 행은 원본 토큰, 정답 범위, 정보원별 관측 범위를 포함한다. 중복 여부는 소문자로 정규화한 전체 토큰열로 확인했다. vocab은 훈련 토큰만 소문자로 바꿔 빈도 2 이상인 단어에 ID를 부여한다. 미등록 기호 `<UNK>`(ID 0)를 포함해 5,790개이며, 검증 토큰의 11.21%가 미등록이다. [어휘 전체](vocab.json) · [변환 예시와 OOV 비율](results/vocab_report.json) · [데이터 통계](results/data_stats.json)

## 3. 모델 재학습과 평가

A/B/C 학습 명령이 models/에 체크포인트를 생성한다. embeddings 명령은 첫 실행 시 고정 리비전의 SciBERT를 내려받고 훈련·검증 문헌 임베딩을 data/embeddings/에 캐시한다. 모델 B·C가 같은 캐시를 사용한다. [SciBERT 체크포인트](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1)

```powershell
& $py main.py train --model A --epochs $cfg.ModelAEpochs
& $py main.py validate --model A
& $py main.py embeddings --device $cfg.Device --encoder $cfg.Encoder --encoder-revision $cfg.EncoderRevision
& $py main.py train --model B --seed $cfg.Seed --epochs $cfg.Epochs --pretrain-epochs $cfg.PretrainEpochs --batch-size $cfg.BatchSize --lr $cfg.LearningRate --device $cfg.Device
& $py main.py validate --model B --device $cfg.Device
& $py main.py train --model C --seed $cfg.Seed --epochs $cfg.Epochs --pretrain-epochs $cfg.PretrainEpochs --batch-size $cfg.BatchSize --lr $cfg.LearningRate --device $cfg.Device
& $py main.py validate --model C --device $cfg.Device
& $py main.py select
& $py main.py test --device $cfg.Device
& $py main.py baseline
& $py main.py analyze --device $cfg.Device
```

select는 검증 전체 개체 F1을 기준으로 모델을 고른다. test는 선택 기록과 데이터·체크포인트 해시를 확인한 뒤 테스트 분할을 평가한다. analyze는 테스트 전체의 정답·예측을 대조하고 오류 범위, 정보원 근거, 단어 빈도와 전이 확률을 기록한다. 저장된 제출 결과에는 서로 다른 문헌의 오류 10건과 사례별 해석이 들어 있다. [오류 사례 10건](results/error_analysis.json) · [성능 그림](results/figures/entity_f1.png)

## 4. 신규 문장 예측

원본 WISER 규칙과 사전 도구용 Python 3.9 환경을 만든다. 사전 다운로드 도구가 AutoNER·UMLS 사전 7개의 크기와 Git blob 해시를 검증해 원본 저장소의 data_constr/Dependency 폴더에 설치한다. UMLS 사전은 원배포자가 안내하는 이용 조건을 확인한다. [규칙과 사전의 출처·이용 조건](https://github.com/BatsResearch/safranchik-aaai20-code/tree/927804bb359f1fd8de309aa3c535fcee6031873b#datasets)

```powershell
py -3.9 -m venv .venv-rules
.\.venv-rules\Scripts\python.exe -m pip install -r requirements-rules.txt
.\.venv-rules\Scripts\python.exe -m nltk.downloader -d ".\.venv-rules\nltk_data" punkt_tab
& $py tools\fetch_rule_data.py
& $py main.py demo --device $cfg.Device
```

demo는 new_inputs.json의 영문 5문장을 각각 독립적으로 처리하고 결과를 results/new_predictions.json에 저장한다. 모델 B는 화학물질 5개와 질병 8개를 예측했다. 다른 예문은 new_inputs.json과 같은 형식의 JSON 파일로 저장하고 demo에 --inputs 파일경로를 추가한다. [실제 입력](new_inputs.json) · [토큰·BIO·개체 예측 5건](results/new_predictions.json)

단위 테스트는 모델 환경에서 아래와 같이 실행한다.

```powershell
& $py -m unittest discover -s tests -v
```
