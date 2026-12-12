# 음향 특성과 머신러닝 기반 한국어 AI 생성 음성 탐지 프로그램

전자공학과 2021104206 김건

[GitHub 저장소](https://github.com/geonkim-career/AI-Voice-Detection)

## 1. 프로젝트 개요

AI 음성 생성 기술의 발전으로 사람의 목소리를 모방한 음성을 실제 음성과 구별하기 어려워지고 있다. 이에 한국어 음성의 시간 영역 및 주파수 영역 특성을 추출하고, 머신러닝을 활용하여 실제 음성과 AI 생성 음성을 판별하는 프로그램을 구현하였다.

본 프로젝트에서는 다음 세 가지를 확인하고자 하였다.

- 음향 특성을 활용하여 실제 음성과 AI 생성 음성을 구별할 수 있는가?
- MFCC에 LFCC와 시간 영역 특성을 추가하면 탐지 성능이 개선되는가?
- 학습에 사용하지 않은 음성 생성 방식도 탐지할 수 있는가?

계획서의 성공 기준은 Test Set의 균형 정확도(Balanced Accuracy) 80% 이상이다. 최종적으로 Logistic Regression 모델은 99.94%의 균형 정확도를 달성하였으며, 개별 음성 파일을 입력하여 판별할 수 있도록 GUI를 구현하였다.

## 2. 데이터셋 구성

본 프로젝트는 HuggingFace의 오픈 소스인 [Zeroth-Korean](https://www.openslr.org/40/) 기반의 한국어 음성 데이터를 활용하였다. 실제 음성 2,000개와 각 발화에 대응하는 TTS 및 VC 음성으로 총 6,000개의 데이터를 구성하였다.

| 구분 | 수량 | 구성 방법 |
| --- | ---: | --- |
| Bonafide (실제 음성) | 2,000 | Zeroth-Korean의 한국어 녹음 |
| TTS (Text-to-Speech) | 2,000 | 녹음에 대응하는 대본을 Edge TTS로 합성 |
| VC (Voice Conversion) | 2,000 | 실제 녹음의 목소리를 Applio RVC로 변환 |
| 합계 | 6,000 | |

원본 음성의 출처는 Zeroth Project이며 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 라이선스로 공개되어 있다.

[전체 음성 데이터셋 (Google Drive)](https://drive.google.com/drive/folders/1RcSMNSQ0YAKRWF3iFxQtqhBvw4rZXbj5)

음성을 전처리하는 과정에서 파일 읽기 오류 1개와 동일한 파형에 서로 다른 라벨이 부여된 파일 2개를 확인하였다 ([제외 파일 기록](results/excluded.csv)). 해당 파일을 제외한 5,997개를 최종 실험에 사용하였다.

동일한 원본 발화에서 파생된 음성과 동일한 전처리 파형은 하나의 그룹으로 구성하여 학습, 검증 및 평가 데이터에 중복으로 포함되지 않도록 분할하였다. 분할 간 동일 원본 발화 및 동일 전처리 파형의 중복은 각각 0건으로 확인하였다 ([데이터 분할 기록](results/splits.csv)).

| 데이터 구분 | Bonafide | TTS | VC | 합계 |
| --- | ---: | ---: | ---: | ---: |
| Train Set | 1,198 | 1,200 | 1,199 | 3,597 |
| Validation Set | 400 | 400 | 400 | 1,200 |
| Test Set | 400 | 400 | 400 | 1,200 |
| 합계 | 1,998 | 2,000 | 1,999 | 5,997 |

## 3. 구현 방법 및 강의 연계

프로그램은 음성 전처리, 음향 특성 추출, 모델 학습 및 판정 기준 선정, 성능 평가, 개별 음성 판별의 순서로 구성하였다.

```text
WAV / FLAC 입력
    -> 음성 전처리
    -> 55차원 음향 특성 추출
    -> 머신러닝 모델
    -> 생성 음성 점수와 임계값 비교
    -> 실제 음성 또는 AI 생성 음성 판정
```

### 음성 전처리 및 특성 추출

음성 파일을 Mono 및 16 kHz로 통일하고, 최대 중앙 4초 구간을 사용한다. 0.25초 미만의 음성은 제외하며, 파형의 평균을 빼 DC 성분을 제거한다.

25 ms 프레임과 10 ms 이동 간격으로 FFT를 수행하고 주파수 영역의 특성을 추출한다. 또한 음성 파형에서 시간 영역의 통계적 특성을 계산한다.

| 음향 특성 | 차원 | 설명 |
| --- | ---: | --- |
| MFCC | 26 | Mel Scale 기반 켑스트럼 계수 13개의 평균과 표준편차 |
| LFCC | 26 | 선형 주파수 간격 기반 켑스트럼 계수 13개의 평균과 표준편차 |
| 시간 영역 특성 | 3 | Kurtosis, Lag-8 Autocorrelation, Crest Factor |
| 합계 | 55 | 모델에 입력하는 특성 벡터 |

### 모델 학습 및 평가

Logistic Regression과 MLP를 비교하고, 음향 특성을 사용하지 않는 Dummy Classifier를 성능 비교의 기준으로 설정하였다. 입력값의 표준화는 Train Set에서 계산한 평균과 표준편차를 기준으로 수행한다.

각 모델의 판정 임계값은 Validation Set의 Balanced Accuracy를 기준으로 결정한다. 이후 Balanced Accuracy와 ROC-AUC를 비교하여 최종 모델을 선정한다. 두 지표가 모두 동일하면 구조가 상대적으로 단순한 Logistic Regression을 선택한다. 선정된 모델과 임계값은 Test Set에서 변경하지 않고 최종 성능을 평가한다.

### 강의 연계 및 확장

| 강의 내용 | 프로젝트 적용 |
| --- | --- |
| WAV 파일 처리 | 음성 파일 읽기, 채널 및 샘플링 주파수 처리 |
| 행렬 연산 | 음향 특성 계산에 사용되는 행렬 곱과 내적 |
| 난수 및 통계 | 평균, 표준편차, 난수 시드를 활용한 데이터 분할 및 반복 실험 |
| 머신러닝 | Logistic Regression, MLP 학습 및 성능 비교 |
| 딥러닝 실행 환경 | Google Colab에서 모델 학습과 결과 시각화 |

강의 실습에서 배운 내용을 바탕으로 MFCC와 LFCC를 활용한 음향 특성 추출, 원본 발화 단위의 데이터 분할, 미학습 생성 방식에 대한 평가 및 GUI를 추가하여 실제 음성 탐지 문제로 확장하였다.

## 4. 개발 및 실행 환경

- OS: Google Colab (Linux, CPU)
- 언어: Python 3.13.18
- 주요 라이브러리: NumPy 2.4.6, SciPy 1.16.3, SoundFile 0.14.0, pandas 2.2.3, scikit-learn 1.6.1, Matplotlib 3.10.0, threadpoolctl 3.8.0
- GUI: Gradio (Notebook의 GUI 실행 셀에서 설치)

개발 및 실행 환경에 대한 상세 내용은 [실행 환경 기록](results/environment.json)에 작성되어있다.

## 5. 실행 방법

[AI_Voice_Detection.ipynb](AI_Voice_Detection.ipynb)를 [Google Colab](https://colab.research.google.com/)에서 실행한다.

### 5.1 저장된 음향 특성을 이용한 실행 (권장)

1. 제출 데이터의 `data/voice_features.csv.gz` 파일을 준비한다.
2. Notebook의 첫 번째 코드 셀에서 `DATA_DIR = None`을 유지한다.
3. Colab의 **런타임 → 모두 실행**을 선택하고, 파일 업로드 창이 나타나면 `voice_features.csv.gz`를 압축 상태로 업로드한다.
4. 모델 학습과 성능 평가가 완료되면 Notebook의 출력 결과와 Colab의 `results/` 폴더에서 CSV 및 그래프를 확인한다. 마지막 셀에서는 GUI가 실행된다.

```python
DATA_DIR = None
```

저장된 특성 파일에는 원본 6,000개의 검사 기록과 계산된 음향 특성이 포함되어 있다. 음성 파일 전체를 다시 처리하지 않고 모델 학습 및 평가를 재현할 수 있다.

### 5.2 원본 음성 데이터를 이용한 실행

1. [전체 음성 데이터셋](https://drive.google.com/drive/folders/1RcSMNSQ0YAKRWF3iFxQtqhBvw4rZXbj5)의 바로가기를 Google Drive에 추가한다.
2. 첫 번째 코드 셀의 `DATA_DIR`을 실제 데이터 폴더 경로로 변경한다.
3. 전체 코드를 실행하고 Google Drive 연결을 허용한다.

```python
DATA_DIR = "/content/drive/MyDrive/Korean_Voice_6000"
```

해당 폴더에는 `Voice_01.zip`부터 `Voice_16.zip`까지의 압축 파일이 있어야 한다. 이미 압축을 해제하였다면 `bonafide`와 `spoof` 폴더가 포함된 경로를 지정해도 된다. 원본 음성을 직접 처리하는 경우 별도의 특성 파일 업로드 없이 전체 음성의 특성을 추출한다. 동일한 실험을 재현하려면 새로 무작위 추출하지 않고 위의 고정된 데이터셋을 사용한다.

### 5.3 개별 음성 판별 및 GUI 실행

기존 모델의 학습이 완료된 상태에서 Notebook의 '개별 음성 파일 탐지' 코드 셀에 다음과 같이 설정하면 WAV 또는 FLAC 파일을 직접 업로드하여 판별할 수 있다.

```python
UPLOAD = True
```

GUI는 Notebook의 마지막 'GUI 기반 음성 탐지 프로그램' 셀을 실행한다.

```python
RUN_GUI = True
```

Gradio가 설치된 후 생성된 GUI에서 WAV 또는 FLAC 파일을 선택하고 **음성 판별**을 실행한다. 실제 음성 또는 AI 생성 음성이라는 판정 결과, 생성 음성 점수, 임계값 및 처리 시간(ms)을 확인할 수 있다.

처리 시간은 파일 업로드 시간을 제외하고 음성 전처리, 특성 추출 및 모델 판별에 걸린 시간을 측정한다. 동일한 Colab 런타임에서 모델 학습이 끝났다면 음성 파일마다 다시 학습할 필요가 없다. GUI 공유 주소는 임시 공개 주소이므로 시연용 음성만 사용하고, 시연이 끝나면 런타임을 종료한다.

### 5.4 실행에 필요한 파일과 결과

| 파일 또는 폴더 | 용도 |
| --- | --- |
| `AI_Voice_Detection.ipynb` | 전체 구현 및 실행 코드 |
| `data/voice_features.csv.gz` | 저장된 검사 기록 및 음향 특성 |
| `data/`의 FLAC 예시 파일 4개 | 개별 음성 판별 및 오분류 사례 시연 |
| `results/` | 실행 시 생성되는 성능 지표, 분할 기록, 오분류 기록 및 그래프 |

실험 결과는 `results/`에 저장하며, 아래 각 분석에서 해당 CSV와 그래프를 확인할 수 있다.

## 6. 실험 결과 및 분석

### 6.1 모델별 탐지 성능

Test Set 1,200개에는 실제 음성이 400개, AI 생성 음성이 800개 포함되어 있다. 클래스 간 데이터 수가 다르므로 두 클래스의 정답률을 동일한 비중으로 반영하는 Balanced Accuracy를 주요 평가 지표로 사용하였다.

| 모델 | Accuracy | Balanced Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 66.67% | 50.00% | 66.67% | 100.00% | 0.8000 | 0.5000 |
| Logistic Regression | 99.92% | 99.94% | 100.00% | 99.88% | 0.9994 | 1.0000 |
| MLP | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 | 1.0000 |

Validation Set에서 두 학습 모델의 Balanced Accuracy와 ROC-AUC가 동일하여 Logistic Regression을 최종 모델로 선정하였다. Test Set에서 99.94%의 Balanced Accuracy를 달성하여 계획서의 목표인 80% 이상을 충족하였다.

![모델별 Test Balanced Accuracy](results/01_models.png)

![최종 Logistic Regression 모델의 혼동행렬](results/02_confusion.png)

혼동행렬에서 실제 음성 400개는 모두 정확하게 판별하였으며, 생성 음성 800개 중 799개를 탐지하였다.

![모델별 ROC 곡선](results/03_roc.png)

Logistic Regression의 ROC-AUC는 1.0이지만 임계값 0.5에서는 생성 음성 1개를 놓쳤다. 실제 음성의 최대 생성 점수(약 0.1352)보다 생성 음성의 최소 점수(약 0.4663)가 높아 점수 순서는 모두 올바르게 구분되었으나, 해당 생성 음성의 점수가 설정한 임계값보다 낮기 때문이다.

결과 파일: [모델 선정](results/validation.csv), [모델별 성능](results/models.csv), [개별 평가 결과](results/predictions.csv)

### 6.2 음향 특성과 판정 임계값에 따른 비교

| 특성 조합 | 차원 | 판정 임계값 | Balanced Accuracy |
| --- | ---: | ---: | ---: |
| MFCC | 26 | 0.6274 | 98.63% |
| MFCC + LFCC + 시간 영역 특성 | 55 | 0.5 | 99.94% |

복합 음향 특성을 사용한 경우 균형 정확도가 약 1.31%p 증가하였으며, 오탐은 4개에서 0개, 미탐은 14개에서 1개로 감소하였다. 다만 각 실험의 임계값이 다르고 LFCC와 시간 영역 특성의 기여를 개별적으로 분리하지 않았으므로, 특정 특성만의 효과로 단정할 수는 없다.

55개 특성으로 학습한 최종 모델의 기본 임계값과 Validation Set에서 선정한 임계값은 모두 0.5였다. 두 조건에서 오탐률(FPR)은 0%, 미탐률(FNR)은 0.125%로 동일하였다.

결과 파일: [특성 조합 비교](results/features.csv), [임계값 비교](results/thresholds.csv)

### 6.3 미학습 생성 방식에 대한 탐지 성능

TTS와 VC를 각각 Train Set 및 Validation Set에서 제외한 뒤, 동일한 Test 음성에 대한 탐지율을 비교하였다.

| 평가 대상 | 두 생성 방식 학습 | 해당 생성 방식 제외 | 제외 시 미탐 수 |
| --- | ---: | ---: | ---: |
| TTS 400개 | 100.00% | 98.75% | 5개 |
| VC 400개 | 99.75% | 69.50% | 122개 |

![생성 방식별 미탐 수 비교](results/04_missed.png)

VC를 학습에서 제외하면 VC 탐지율이 30.25%p 감소하였다. 이러한 감소가 학습 데이터 수의 차이 때문인지 확인하기 위해 학습 데이터 수를 2,396개, 검증 데이터 수를 800개로 동일하게 맞추는 추가 실험을 진행하였다.

| 학습 조건 | VC 탐지 수 (400개 기준) | VC 탐지율 |
| --- | ---: | ---: |
| TTS만 학습 | 279개 | 69.75% |
| TTS와 VC를 혼합하여 학습 (10회 반복) | 399~400개 | 99.75~100.00% (평균 99.775%) |

데이터 수가 동일한 조건에서도 학습에 포함된 음성 생성 방식에 따라 탐지 성능이 크게 달라졌다. 따라서 높은 탐지 성능을 얻기 위해서는 학습 데이터의 양뿐 아니라 생성 방식의 다양성도 고려해야 한다.

결과 파일: [생성 방식 제외 실험](results/generation.csv), [학습 데이터 수 통제 실험](results/matched.csv)

### 6.4 개별 판별 결과 및 한계

최종 Logistic Regression 모델은 Test Set의 실제 음성 400개를 모두 올바르게 판정하였으며, AI 생성 음성 800개 중 VC 음성 1개를 놓쳤다.

| 예시 파일 | 생성 음성 점수 | 판정 |
| --- | ---: | --- |
| `bonafide_00002.flac` | 0.000002 | Bonafide |
| `tts_00002.flac` | 0.998490 | Spoofed |
| `vc_00002.flac` | 0.999966 | Spoofed |
| `vc_00597.flac` | 0.466314 | Bonafide (오분류) |

최종 Logistic Regression 모델은 Test Set 1,200개 중 1,199개를 정확하게 판별하였다. 오분류된 vc_00597.flac은 실제 음성을 기반으로 생성한 VC 음성으로, 생성 음성 점수가 약 0.4663으로 판정 임계값인 0.5보다 낮아 실제 음성으로 잘못 분류되었다.

실제 음성과 TTS의 원본 샘플링 주파수는 모두 16 kHz였으나 VC는 32 kHz, 44.1 kHz, 48 kHz로 구성되어 있었다. 전처리 과정에서 모든 음성을 16 kHz로 통일하였지만, 음성 생성 방식과 원본 샘플링 주파수가 각각 탐지 성능에 미치는 영향은 독립적으로 검증하지 못하였다.

또한 본 실험은 제한된 데이터셋과 음성 생성 도구를 기반으로 수행하였으므로, 새로운 화자와 음성 생성 방식에 대해서도 동일한 탐지 성능이 나타난다고 단정할 수 없다. 향후 다양한 음성 생성 모델과 실제 통화 환경을 대상으로 추가 검증이 필요하다.

결과 파일: [개별 음성 판별](results/demo.csv), [오분류 사례](results/mistakes.csv), [음성 조건별 성능](results/conditions.csv)

## 7. AI 활용 내역

AI를 활용해 음성 탐지 프로그램의 초기 코드 작성과 강의 범위를 넘어서는 기능을 구현하였다.

- 원본 음성 데이터 불러오기 및 반복적인 파일 처리 코드
- MFCC, LFCC 및 시간 영역 통계 특성 추출 코드
- 같은 원본 발화 및 동일 파형이 분할 간 중복되지 않도록 구성하는 코드
- 특정 생성 방식을 제외한 실험과 데이터 수를 통제한 반복 실험 코드
- Gradio 기반 GUI와 기존 음성 판별 함수 연결

Google Colab에서 코드를 실행하여 저장된 음성 6,000개의 검사 기록, 최종 데이터 수, 55차원 특성 구성 및 분할 간 중복 여부를 확인하였다. 또한 모델별 성능 지표와 미학습 생성 방식에 대한 평가 결과를 비교하고, Notebook에 실행 결과를 기록하였다. GUI가 실행되는 것을 확인하였다. 개별 음성 판별 결과는 `demo.csv`에 기록된 예시 4개의 생성 점수 및 판정 결과를 기존 Test 결과와 비교하여 확인하였다.

## 8. 참고 자료

- [Zeroth-Korean (OpenSLR)](https://www.openslr.org/40/) - 한국어 원본 음성 데이터셋
- [Edge TTS](https://github.com/rany2/edge-tts) - TTS 음성 생성
- [Applio RVC](https://github.com/IAHispano/Applio) - VC 음성 생성
- [ASVspoof 2021](https://www.asvspoof.org/index2021.html) - AI 음성 위변조 탐지 및 LFCC 기반 평가 참고
- [SoundFile](https://python-soundfile.readthedocs.io/) - 음성 파일 읽기
- [SciPy](https://docs.scipy.org/doc/scipy/reference/signal.html) - 음성 신호 처리
- [scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html) - 머신러닝 모델 학습 및 평가
- [Gradio](https://www.gradio.app/) - 음성 탐지 GUI
