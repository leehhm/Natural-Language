# 구현 및 AI 사용 기록

## 외부 자료와 적용 범위

| 자료 | 이번 실험에서 사용한 부분 |
|---|---|
| Li 등(2021)의 CHMM | 고정 BERT 표현에서 전이와 정보원별 방출 확률을 구하는 모델 C의 설계 근거. 실험 범위는 다중 정보원 HMM과 CHMM의 비교로 한정했다. [논문](https://aclanthology.org/2021.acl-long.482/) |
| CHMM-ALT 체크아웃 | 커밋 `b6a5c90344531c9c335f0d4346cd9fb6d7f9642e`의 BC5CDR 분할과 30개 규칙의 관측을 읽었다. 신규 문장에는 같은 체크아웃의 WISER 태깅·연결 규칙과 토큰 범위 변환 함수를 호출했다. [원본 저장소](https://github.com/Yinghao-Li/CHMM-ALT/tree/b6a5c90344531c9c335f0d4346cd9fb6d7f9642e) · [원본 라이선스](https://github.com/Yinghao-Li/CHMM-ALT/blob/b6a5c90344531c9c335f0d4346cd9fb6d7f9642e/LICENSE) |
| SciBERT | `allenai/scibert_scivocab_uncased`의 고정된 마지막 층에서 원본 단어의 첫 서브워드 벡터를 얻었다. [논문](https://aclanthology.org/D19-1371/) · [사용한 체크포인트](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) |
| WISER 실험 사전과 토큰화 도구 | 원저자가 배포한 AutoNER·UMLS 사전 7개와 spaCy 영문 모델·NLTK·pytokenizations를 사용했다. 설치 도구는 사전별 바이트 수와 원본 Git blob 해시를 검증한다. UMLS 이용 조건은 배포자가 안내한다. [사전 출처 및 조건](https://github.com/BatsResearch/safranchik-aaai20-code/tree/927804bb359f1fd8de309aa3c535fcee6031873b#datasets) |
| 기존 의료 NER 실험 | 이전 프로젝트 `Medical_NER_HMM/models.py`의 소문자 토큰열·왼쪽 최장 일치 방식을 보조 사전 평가에 적용했다. 현재 BC5CDR 문서와 어휘로 사전을 다시 구축하고 성능을 측정했다. |

## 프로젝트 구현과 변경 이유

| 작업 | 구현 내용과 이유 |
|---|---|
| 데이터와 어휘 | `src/data_adapter.py`가 문헌별 원본 토큰과 [시작, 끝) 범위를 보존한다. `src/vocabulary.py`는 훈련 문헌만으로 소문자 빈도 2 이상의 어휘를 구축해 모든 모델의 OOV 판정 기준을 맞췄다. |
| HMM과 CHMM | `src/hmm.py`, `src/chmm.py`, `src/inference.py`에 약한 라벨 기반 초기화, 학습, BIO 전이 제약과 디코딩을 구현했다. B와 C는 전이 계산과 학습 절차를 함께 사용한다. B는 문서 내 모든 위치에서 공유하는 정보원별 방출 파라미터를 학습하고 C는 토큰 임베딩에서 같은 크기의 방출 분포를 계산한다. |
| 정렬 및 캐시 | `src/embeddings.py`가 긴 문헌을 단어 경계에서 나눠 SciBERT 벡터를 계산하고 원래 순서로 연결한다. SQLite 캐시에 인코더 버전과 문서 토큰 해시를 저장해 다른 입력의 벡터를 잘못 재사용하는 일을 방지한다. |
| 모델 선택 및 평가 | `src/evaluate.py`에서 전체·유형별·IV/OOV별 exact-span 점수와 정보원 탐지 여부별 재현율을 계산한다. `src/selection.py`와 `src/final_evaluation.py`가 검증 F1로 선정한 모델과 체크포인트·데이터 식별값을 대조한 뒤 테스트를 평가한다. |
| 보조 기준선 | `src/dictionary_baseline.py`가 훈련 정답으로 만든 표제어 사전 전체와, 모든 구성 토큰이 훈련 어휘에 있는 항목만 남긴 사전을 같은 평가기로 비교한다. 두 정책에서 OOV 개체에 대한 차이가 생기는 이유를 확인할 수 있다. |
| 오류 및 신규 입력 | `src/error_analysis.py`, `src/figures.py`, `src/post_evaluation.py`가 서로 다른 실패 문헌 10개의 근거와 확률 그림을 생성한다. `src/weak_sources.py`는 구버전 규칙을 별도 Python 환경에서 실행해 입력 문장마다 정보원 30개의 출력을 학습 순서대로 모델에 전달한다. |

## AI 사용

제출본의 데이터 통계에는 원본 폴더를 프로젝트 기준 상대 경로로 기록했다. 이 메타데이터로 검증 모델 선택과 CPU 테스트, 두 사전의 평가를 다시 실행해 기존의 개체별 집계와 일치함을 확인했다.

Codex를 코드 및 테스트 작성, CPU 환경 준비, 기존 실험 산출물 검증, 보조 기준선 실행, 시각화와 문서·보고서 작성에 사용했다. `results/error_analysis.json`의 `manual_review` 10건은 문헌 문맥, 정답·예측, 정보원 출력과 모델 점수를 바탕으로 작성한 **Codex의 사례별 해석**이다. 신규 입력은 이전 계획의 예문 5개를 그대로 사용했고, 이 문장들의 출력은 저장된 모델 B의 CPU 추론 결과이다. [오류 검토 기록](results/error_analysis.json) · [신규 입력 예측](results/new_predictions.json)

## 역할과 최종 제출본

| 담당 | 작업 |
|---|---|
| 제출자 | 모델 비교 방향과 CPU 실행 방식을 결정하고 실험 단계를 실행했다. 오류 사례·신규 입력 예측과 지표의 의미를 검토하고, 보고서를 직접 편집해 최종 PDF를 확정했다. |
| Codex (AI 도구) | 구현과 테스트 작성, 실행 환경 구성, 데이터·결과 검산, 그림과 문서 초안 작성, 제출 파일 점검을 지원했다. |

GitHub 제출에는 코드를 처음부터 실행해 체크포인트를 생성하는 절차와 CPU 실행 설정을 README에 기록했다. 보고서는 제출자가 지정한 최종 PDF를 사용한다. [재현 안내](README.md) · [최종 보고서](report.pdf)
