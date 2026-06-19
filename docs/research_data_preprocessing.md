# 데이터 전처리 기법을 활용한 이미지 인식 추론 속도 개선 프로젝트 계획 보고서

## 실행요약

이 프로젝트의 핵심 목표는 **이미지 인식 성능을 거의 유지하면서 추론 시간을 줄이는 것**이다. 다만 사전학습된 컴퓨터 비전 모델은 보통 입력 크기와 정규화 방식이 이미 정해져 있으므로, 실험의 기준선은 “완전 무전처리”가 아니라 **모델이 원래 요구하는 최소 전처리만 적용한 상태**로 정의하는 것이 맞다. 예를 들어 TorchVision의 ResNet50, MobileNetV3-Small, EfficientNet-B0 가중치는 각각 정해진 resize, center crop, 정규화를 전제로 하며, 이 조건을 벗어나면 정확도가 흔들릴 수 있다. 따라서 본 보고서는 **추가 최적화 전처리 없음** 대 **추가 최적화 전처리 적용**을 비교하는 방식으로 설계를 제안한다. citeturn17view0turn17view1turn17view2turn22view1

가장 효과가 큰 첫 번째 수단은 대개 **입력 해상도 축소**이다. 이미지의 가로와 세로를 함께 줄이면 처리해야 할 픽셀 수가 빠르게 감소하고, 이는 합성곱 계열 모델과 실시간 탐지 모델의 연산량 감소로 이어진다. 최근 연구는 단순한 bilinear/bicubic 리사이즈 대신 **과제 친화적인 리사이즈**를 쓰면 더 작은 해상도에서도 정확도를 더 잘 보존할 수 있음을 보여주었다. 동시에 PyTorch와 TensorFlow 공식 문서는 실제 병목이 모델 자체가 아니라 **입력 파이프라인, 메모리 복사, CPU 전처리**일 수 있으므로, 데이터 로딩과 전처리를 병렬화하고 겹쳐서 실행해야 유휴시간을 줄일 수 있다고 설명한다. citeturn7search15turn12search0turn19view4turn20view0

실무적으로 가장 추천되는 실험 순서는 다음과 같다. 먼저 **분류 과제**에서 ImageNet 계열 검증셋과 ResNet50, MobileNetV3-Small, EfficientNet-B0를 사용해 기준선을 만든다. 그다음 해상도 축소, 중심/ROI 크롭, 종횡비 보존 리사이즈, 경량 노이즈 제거, CLAHE를 하나씩 붙여 보며, **정확도 하락 허용폭을 미리 정한 뒤** 그 조건을 만족하는 가장 빠른 조합을 고른다. 그 다음 단계에서 필요하면 COCO와 Ultralytics YOLO 계열 소형 모델로 **객체 탐지 확장 실험**을 수행한다. 평가 지표는 정확도·정밀도·재현율·F1 또는 mAP50-95와 함께, **모델 순수 추론 시간**과 **엔드투엔드 시간**을 모두 분리해서 본다. citeturn4search0turn4search7turn17view0turn17view1turn17view2turn21view0turn13search0turn14search0turn14search1turn14search2turn13search4turn19view2

본 보고서의 결론은 명확하다. **가장 먼저 시도할 전처리 조합은 “적절한 해상도 축소 + 올바른 보간법 + 입력 파이프라인 병렬화”**이며, 데이터가 실제로 어둡거나 노이즈가 많을 때만 **약한 denoise 또는 CLAHE**를 보조적으로 붙이는 것이 좋다. OpenCV 공식 문서는 축소 시 `INTER_AREA`를 권장하고, GaussianBlur와 fastNlMeansDenoising, CLAHE의 사용 조건도 분명히 제시한다. 반면 heavy denoise는 정확도 회복에는 도움이 될 수 있어도 CPU 시간을 크게 써서 전체 속도를 오히려 악화시킬 수 있으므로, 본 프로젝트에서는 **후순위 후보**로 두는 것이 합리적이다. citeturn18view0turn18view1turn18view2turn18view3turn19view4

## 목표와 문제 정의

이 프로젝트의 목표는 **동일한 인식률 수준을 유지하면서 이미지 인식 처리 시간을 줄이는 것**이다. 사용자의 문제 정의를 그대로 옮기면, 현재 파이프라인은 원본 이미지가 그대로 들어오거나 최소 전처리만 적용된 상태에서 모델이 추론을 수행하고 있고, 그 과정에서 **높은 연산량**, **긴 대기 시간**, **노이즈가 많은 입력**, **불필요하게 큰 해상도**가 함께 속도 저하를 만든다. 공식 문서 관점에서도 이런 문제는 모델 한 개의 문제가 아니라, 데이터 로딩·전처리·GPU 복사·추론이 연결된 **전체 시스템 문제**로 보는 편이 맞다. PyTorch와 TensorFlow는 모두 비효율적인 입력 파이프라인이 GPU를 기다리게 만들 수 있다고 설명한다. citeturn19view4turn20view0

여기서 가장 중요한 정의 하나가 있다. **“전처리를 하지 않은 이미지”**라는 표현은 실험에서는 그대로 쓰기 어렵다. 이유는 ResNet50 같은 다수의 분류 모델이 224 크롭과 정규화를, YOLO 계열은 `imgsz`, `conf`, `iou` 같은 입력·후처리 조건을 사실상 전제로 쓰기 때문이다. 따라서 보고서에서는 기준선을 다음처럼 재정의한다. **기준선은 모델이 원래 요구하는 최소 입력 변환만 적용한 경우**, 개선안은 **추가 최적화 전처리**를 붙인 경우로 둔다. 이렇게 해야 실험이 공정하고 재현 가능하다. citeturn17view0turn17view1turn17view2turn21view2

이 프로젝트의 가설은 세 가지로 정리할 수 있다. 첫째, **입력 해상도를 줄이면** 대체로 가장 큰 속도 개선이 나타난다. 둘째, **노이즈 제거·대비 보정 같은 품질 보정 전처리**는 데이터 상태가 나쁠 때만 도움이 되고, 데이터가 깨끗하면 오히려 손해일 수 있다. 셋째, 모델의 추론 시간만 보는 것이 아니라 **읽기–디코딩–전처리–GPU 전송–추론–후처리 전체 시간**을 함께 봐야 진짜 개선 여부를 판단할 수 있다. 이런 접근은 MLPerf Inference처럼 속도와 정확도를 동시에 보는 벤치마크 철학과도 맞다. citeturn7search15turn21view0turn22view0turn22view1

## 배경 이론과 핵심 근거

이미지 전처리로 속도를 높이는 가장 단순한 원리는 **“모델이 읽는 픽셀 수를 줄이는 것”**이다. 많은 비전 모델은 입력 공간 해상도에 매우 민감하고, 작은 입력은 연산 비용을 낮추지만 정확도 손실을 부를 수 있다. Talebi와 Milanfar의 연구는 이런 trade-off를 전제로, 단순 리사이즈 대신 **학습된 리사이저**를 쓰면 더 작은 입력에서도 과제 성능을 더 잘 살릴 수 있음을 보였다. 2024년 발표된 적응형 리사이징 계열 연구들도 리사이즈 방식이 성능에 실질적인 영향을 준다고 다시 확인했다. citeturn7search15turn12search0

전통적인 전처리 기법 가운데 실무 가치가 가장 높은 것은 **리사이즈, 크롭, 색공간 변환, 경량 블러, CLAHE**다. OpenCV는 축소 시 `INTER_AREA`를, 확대 시 `INTER_LINEAR` 또는 더 느린 `INTER_CUBIC`을 권장한다. 또 `cvtColor()`는 색공간 변환에 쓰이며, OpenCV의 기본 채널 순서는 흔히 RGB로 오해되지만 실제로는 **BGR**라는 점도 구현 오류를 막는 데 중요하다. citeturn18view0turn18view4

노이즈 처리 측면에서 OpenCV는 GaussianBlur, medianBlur, Non-local Means 계열을 제공한다. GaussianBlur는 작은 커널과 적당한 sigma로 약한 노이즈를 부드럽게 없앨 때 적합하고, fastNlMeansDenoising은 더 강한 노이즈 제거용이지만 계산 부담이 크다. CLAHE는 전체 히스토그램 균등화보다 국소 대비를 올리는 방식이라 저조도 이미지나 흐린 대비의 입력에서 유용할 수 있다. 다만 이런 품질 개선 전처리는 **정확도를 도와줄 수는 있어도 속도를 항상 도와주지는 않는다**. 전처리 자체의 비용이 크면 전체 엔드투엔드 시간은 늘 수 있기 때문이다. citeturn18view1turn18view2turn18view3turn19view4

속도 문제를 더 복잡하게 만드는 요인은 **유휴시간**이다. PyTorch는 `DataLoader`의 `num_workers > 0`, `pin_memory=True`가 비동기 로딩과 호스트→GPU 복사 가속에 도움이 될 수 있다고 설명한다. 다만 한국어 공식 튜토리얼은 `pin_memory()`를 무조건 쓰는 것이 답은 아니며, 경우에 따라 `tensor.pin_memory().to(device, non_blocking=True)`가 오히려 느릴 수도 있으므로 반드시 실측해야 한다고 경고한다. TensorFlow 역시 `prefetch`, `interleave`, `map(num_parallel_calls=AUTOTUNE)`, `cache`를 통해 입력 준비 작업을 계산과 겹치게 해야 한다고 안내한다. 즉, 이 프로젝트는 “전처리 알고리즘 비교”이면서 동시에 “입력 파이프라인 최적화” 과제이기도 하다. citeturn19view4turn19view5turn20view0

아래 표는 본 프로젝트에서 우선 검토할 전처리 후보를 실무 관점에서 정리한 것이다. 표의 “계산 부담”과 “예상 속도 영향”은 OpenCV 공식 문서와 최근 리사이즈/효율화 논문을 바탕으로 한 **실무 추정치**다. citeturn18view0turn18view1turn18view2turn18view3turn7search15turn12search0

| 전처리 기법 | 쉬운 설명 | 장점 | 단점 | 계산 부담 | 예상 속도 영향 | 구현 난이도 | 권장 초기값 |
|---|---|---|---|---|---|---|---|
| 해상도 축소 | 큰 이미지를 더 작은 입력으로 줄임 | 가장 큰 속도 개선 가능성 | 너무 줄이면 정확도 하락 | 낮음 | 매우 긍정적 | 낮음 | 224→192→160 또는 640→512→448 |
| 중심 크롭 | 가운데만 잘라서 봄 | 배경 제거, 픽셀 감소 | 물체가 중앙에 없으면 위험 | 낮음 | 긍정적 | 낮음 | 짧은 변 기준 85~95% 유지 |
| ROI 크롭 | 필요한 부분만 잘라서 봄 | 큰 속도 개선 가능 | ROI 찾는 추가 단계 필요 | 중간 | 조건부 매우 긍정적 | 중간~높음 | 고정 카메라 또는 1단계 탐지기 필요 |
| 종횡비 보존 리사이즈 | 찌그러뜨리지 않고 줄임 | 정확도 보존에 유리 | 패딩이 늘면 이득이 줄 수 있음 | 낮음 | 긍정적 | 낮음 | 탐지는 letterbox, 분류는 shorter-side resize |
| 그레이스케일 변환 | 색 대신 밝기 정보만 사용 | 채널 단순화, 잡음 감소 가능 | 색 정보가 중요한 과제에서는 위험 | 낮음 | 미세하게 긍정적 또는 무효 | 낮음 | 회색 1채널 후 3채널 복제 검증 |
| GaussianBlur | 살짝 흐리게 해서 작은 노이즈 제거 | 구현이 쉽고 안정적 | 경계가 약해질 수 있음 | 낮음 | 데이터가 나쁘면 간접적 긍정 | 낮음 | kernel 3x3, sigma 0.5~1.0 |
| MedianBlur | 점 잡음 제거 | salt-and-pepper 노이즈에 강함 | 일반 이미지에서는 이득 제한적 | 낮음~중간 | 조건부 긍정 | 낮음 | kernel 3 |
| fastNlMeansDenoising | 강한 노이즈 제거 | 품질 회복 효과 큼 | CPU 비용 큼, 속도 악화 가능 | 높음 | 보통 부정적 | 중간 | h=3, template=7, search=21 |
| CLAHE | 지역 대비를 높임 | 저조도·저대비 이미지에 도움 | 과도하면 노이즈 강조 | 중간 | 간접적 긍정 또는 무효 | 중간 | clipLimit 2.0, tile 8x8 |
| 학습형 리사이저 | 과제 맞춤형 다운스케일러 | 더 작은 해상도에서도 정확도 보존 가능 | 학습·통합 비용 큼 | 높음 | 장기적으로 매우 긍정적 | 높음 | 별도 학습 모듈 |

## 실험 설계

이번 프로젝트는 **분류를 주 실험**, **객체 탐지를 확장 실험**으로 두는 것이 가장 좋다. 분류는 전처리 효과를 깔끔하게 보기에 좋고, 객체 탐지는 실제 서비스 적용성을 확인하는 용도로 이어붙이기 좋다. ImageNet은 대규모 계층형 이미지 데이터셋이고, COCO는 대규모 객체 탐지·분할 데이터셋이다. 국내 데이터가 꼭 필요하면 AI Hub의 이미지 데이터 중 업무 도메인과 가까운 것을 추가 후보로 둘 수 있다. citeturn4search0turn4search7turn4search2

**데이터셋과 모델 후보**는 아래처럼 제안한다. 모델 입력 규격과 공식 전처리 조건은 TorchVision과 Ultralytics 문서를 따른다. ResNet50과 MobileNetV3-Small, EfficientNet-B0는 TorchVision에서 바로 재현 가능하고, YOLO 계열은 `imgsz`, `conf`, `iou`와 함께 속도·정확도 벤치마크를 지원한다. citeturn17view0turn17view1turn17view2turn21view0turn21view2

| 과제 | 데이터셋 후보 | 모델 후보 | 기본 입력 조건 | 비고 |
|---|---|---|---|---|
| 분류 | ImageNet-2012 validation, 지정 없음 시 5k/10k 샘플 subset | ResNet50, MobileNetV3-Small, EfficientNet-B0 | TorchVision 기본 transform 사용 | 주 실험 권장 |
| 탐지 | COCO val2017 또는 safe subset, 지정 없음 | Ultralytics YOLO 계열 소형 모델 | `imgsz`, `conf`, `iou` 고정 후 비교 | 확장 실험 |
| 국내 옵션 | AI Hub 이미지 데이터, 지정 없음 | 도메인 맞춤 모델 | 데이터셋에 따라 입력 조건 정의 | 산업 적용용 |

**가설**은 다음과 같이 둔다.  
첫째, 해상도 축소는 가장 큰 속도 개선을 만든다.  
둘째, 크롭과 종횡비 보존은 해상도 축소의 정확도 손실을 일부 줄인다.  
셋째, 노이즈가 실제로 많은 데이터셋에서는 약한 denoise나 CLAHE가 “작은 입력 크기”의 정확도 손실을 일부 상쇄할 수 있다.  
넷째, 입력 파이프라인을 병렬화하지 않으면 전처리 실험의 효과를 과소평가할 수 있다. citeturn7search15turn12search0turn19view4turn20view0

**동일 인식률을 맞추는 방법**은 이 보고서에서 가장 중요하다. 실험에서는 “정확도가 완전히 똑같아야 한다”보다 **“업무적으로 같은 수준으로 볼 수 있는 허용 오차 안에 들어오면 통과”**로 정의하는 편이 낫다. 권장 기준은 분류에서 **Top-1 정확도 하락 0.2~0.5%p 이하**, 탐지에서 **mAP50-95 하락 0.3~0.7 이하 절대값**이다. 그다음 후보 조합마다 해상도, crop 비율, denoise 세기, CLAHE 파라미터를 바꾸며 **가장 빠르면서 허용 오차 안에 드는 조합**을 찾는다. 탐지라면 추가로 `conf`, `iou`를 검증셋에서 다시 튜닝해 같은 정확도 수준을 맞춘다. Ultralytics 문서는 `imgsz`, `conf`, `iou`가 추론 동작에 직접 영향을 준다고 명시한다. citeturn21view2turn21view0

**평가 지표**는 정확도 계열과 시간 계열을 반드시 분리한다. 분류는 accuracy, precision, recall, F1를, 탐지는 mAP50-95와 recall을 사용한다. 시간은 최소 두 종류를 본다. 하나는 **모델 순수 추론 시간**이고, 다른 하나는 **엔드투엔드 시간**이다. 전자는 전처리와 I/O를 제외한 forward 시간이고, 후자는 디스크 읽기부터 결과 산출까지 전체 시간이다. GPU에서는 `torch.cuda.synchronize()`와 event elapsed time을 써야 측정이 정확하다. citeturn13search0turn14search0turn14search1turn14search2turn13search4turn19view1turn19view2

아래 파이프라인은 권장 실험 흐름이다.

```mermaid
flowchart LR
    A[원본 이미지] --> B[디코딩]
    B --> C[기준선 최소 전처리]
    B --> D[추가 최적화 전처리 후보]
    C --> E[Tensor 변환 및 정규화]
    D --> E
    E --> F[CPU to GPU 전송]
    F --> G[모델 추론]
    G --> H[후처리 및 예측]
    H --> I[정확도 계산]
    H --> J[시간 측정]
    I --> K[동일 인식률 조건 확인]
    J --> K
    K --> L[가장 빠른 조합 선택]
```

**실험 절차**는 다음 순서를 권장한다.  
첫째, 데이터셋, 모델, 하드웨어, 라이브러리 버전을 고정한다.  
둘째, 공식 기본 transform으로 기준선 정확도와 시간을 측정한다.  
셋째, 해상도만 바꾸는 실험부터 수행한다.  
넷째, 해상도 축소에 크롭 또는 종횡비 보존을 결합한다.  
다섯째, 필요할 때만 GaussianBlur, MedianBlur, CLAHE를 추가한다.  
여섯째, noisy subset을 따로 만들어 “노이즈 데이터에서만” denoise의 가치를 본다.  
일곱째, 허용 정확도 안에서 가장 빠른 후보를 뽑는다.  
여덟째, 마지막에만 ONNX, OpenVINO, TensorRT 같은 배포 포맷을 추가 실험해 전처리 효과가 배포 엔진에서도 유지되는지 확인한다. Ultralytics와 MLCommons는 모두 속도·정확도 trade-off와 배포 환경별 비교의 중요성을 강조한다. citeturn21view0turn22view1

아래 표는 바로 실행 가능한 실험 계획의 예시다.

| 실험군 | 데이터셋 | 모델 | 전처리 조합 | 동일 인식률 기준 | 주 지표 |
|---|---|---|---|---|---|
| Baseline-Cls | ImageNet subset | ResNet50 | 공식 기본 transform | 기준선 생성 | Top-1, ms/img |
| R-Only | ImageNet subset | ResNet50 | 224, 192, 160 해상도 비교 | Top-1 하락 ≤ 0.5%p | Top-1, p50/p95 |
| R+Crop | ImageNet subset | ResNet50 | downscale + center crop | Top-1 하락 ≤ 0.5%p | Top-1, ms/img |
| R+Denoise | ImageNet noisy subset | ResNet50 | downscale + Gaussian/Median | Top-1 하락 ≤ 0.5%p | Top-1, F1, ms/img |
| R+CLAHE | 저조도 subset | EfficientNet-B0 | downscale + CLAHE | Top-1 하락 ≤ 0.5%p | Top-1, precision/recall |
| Mobile-Cls | ImageNet subset | MobileNetV3-Small | 동일 조합 반복 | Top-1 하락 ≤ 0.5%p | 속도 비교 |
| Det-Baseline | COCO subset | YOLO 소형 모델 | 기본 `imgsz` | 기준선 생성 | mAP50-95, ms/img |
| Det-Imgsz | COCO subset | YOLO 소형 모델 | `imgsz` 640/512/448 | mAP 하락 ≤ 0.7 | mAP, recall, ms/img |
| Det-Imgsz+CLAHE | 저조도 COCO subset | YOLO 소형 모델 | `imgsz` 축소 + CLAHE | mAP 하락 ≤ 0.7 | mAP, ms/img |

## 구현 세부사항과 파이썬 팁

재현성을 위해 환경은 처음부터 고정하는 편이 좋다. 예시로는 **Python 3.11 계열**, **PyTorch 2.12 문서 기준 API**, **TorchVision 0.27 문서 기준 모델 API**, **TensorFlow 2.16.1 문서 기준 tf.data API**, **Pillow 12.2.0 문서 기준 Image API**, **scikit-learn 1.9 문서 기준 metric API**를 추천한다. 중요한 것은 “최신 버전”보다 **실험 시작 시점의 버전을 고정하고 기록하는 것**이다. citeturn19view0turn17view0turn20view0turn3search1turn13search0

속도 측정의 공정성을 위해 하드웨어 조건도 고정해야 한다. **GPU 1장**, **CPU 코어 수**, **RAM**, **저장장치 종류**, **배치 크기**, **정밀도(FP32/FP16)**를 모두 기록한다. 배치 1은 지연 시간 측정에, 배치 16 이상은 처리량 확인에 더 적합하다. 단, 본 프로젝트의 핵심 목표가 “빠른 응답”이라면 **batch=1 지연 시간**을 1순위로 두는 것이 맞다. MLPerf 역시 정확도뿐 아니라 시나리오별 속도 제약과 지연 시간을 함께 본다. citeturn22view0turn22view1

구현 라이브러리는 전처리에는 **OpenCV**, 모델 추론에는 **PyTorch**, 지표 계산에는 **scikit-learn** 또는 **TorchMetrics/pycocotools**를 권장한다. OpenCV는 resize, blur, denoise, CLAHE, color conversion을 모두 제공하고, PyTorch는 `inference_mode`, `model.eval()`, `torch.cuda.synchronize()`로 정확한 추론 측정에 필요한 API를 제공한다. 분류 이외에 탐지를 할 때는 Ultralytics YOLO 문서가 `imgsz`, `conf`, `iou`, benchmark 모드를 제공하므로 실험 반복이 편하다. citeturn18view0turn18view1turn18view2turn18view3turn18view4turn19view0turn19view1turn21view0turn21view2

OpenCV를 쓸 때는 **BGR → RGB 변환**을 놓치면 안 된다. OpenCV 문서는 `cvtColor()`가 색공간 변환에 사용되며 기본 채널 순서가 BGR라고 설명한다. 따라서 PyTorch 모델에 넣기 전 RGB로 바꾸는 습관이 중요하다. 또한 이미지 축소 시에는 `INTER_AREA`를 쓰는 것이 일반적으로 안전하다. citeturn18view4turn18view0

아래 코드는 가장 먼저 붙여 볼 수 있는 전처리 함수의 예시다. 이 코드는 **해상도 축소, 선택적 denoise, 선택적 CLAHE**를 모두 포함하고 있다. OpenCV의 GaussianBlur, fastNlMeansDenoising, CLAHE API는 공식 문서 기준으로 작성했다. citeturn18view1turn18view2turn18view3

```python
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

@dataclass
class PreprocessConfig:
    out_size: int = 224
    use_gray: bool = False
    denoise: Optional[str] = None   # None | "gaussian" | "median" | "nlm"
    clahe: bool = False
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)

def preprocess_image_cv2(img_bgr: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if img_bgr is None:
        raise ValueError("입력 이미지가 비어 있습니다.")

    # OpenCV는 기본이 BGR이므로 RGB로 바꿔서 모델에 맞춥니다.
    if cfg.use_gray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if cfg.denoise == "gaussian":
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
    elif cfg.denoise == "median":
        img = cv2.medianBlur(img, 3)
    elif cfg.denoise == "nlm":
        img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)

    if cfg.clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clip_limit,
            tileGridSize=cfg.tile_grid_size
        )
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    h, w = img.shape[:2]
    interpolation = cv2.INTER_AREA if cfg.out_size < min(h, w) else cv2.INTER_LINEAR
    img = cv2.resize(img, (cfg.out_size, cfg.out_size), interpolation=interpolation)

    return img
```

추론 시간 측정 코드는 **모델 순수 시간**과 **전체 시간**을 따로 재는 식으로 구성해야 한다. PyTorch는 `inference_mode`가 gradient 추적을 끄지만 `model.eval()`을 자동으로 켜 주지는 않으므로 둘을 함께 써야 한다. 또 CUDA는 비동기이므로 측정 전후에 synchronize가 필요하다. `Event.elapsed_time()`은 밀리초 단위 시간을 돌려준다. citeturn19view0turn19view1turn19view2

```python
import time
import numpy as np
import torch

@torch.inference_mode()
def benchmark_model_only(model, loader, device="cuda", warmup=30):
    model = model.to(device).eval()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    times_ms = []

    # warmup
    for i, (x, _) in enumerate(loader):
        if i >= warmup:
            break
        x = x.to(device, non_blocking=True)
        _ = model(x)

    torch.cuda.synchronize()

    for x, _ in loader:
        x = x.to(device, non_blocking=True)

        starter.record()
        _ = model(x)
        ender.record()

        torch.cuda.synchronize()
        times_ms.append(starter.elapsed_time(ender))

    return {
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "num_samples": len(times_ms),
    }

@torch.inference_mode()
def benchmark_end_to_end(model, dataloader, device="cuda"):
    model = model.to(device).eval()
    times_ms = []

    for x, _ in dataloader:
        t0 = time.perf_counter()
        x = x.to(device, non_blocking=True)
        _ = model(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    return {
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }
```

입력 파이프라인 최적화는 결과에 큰 차이를 만든다. PyTorch는 `DataLoader`의 비동기 로딩을 공식적으로 권장하며, `num_workers > 0`과 `pin_memory=True`가 GPU 환경에서 유리할 수 있다고 설명한다. 다만 한국어 공식 튜토리얼은 `pin_memory + non_blocking`이 항상 빠른 것은 아니라고 하므로, **본 프로젝트에서는 이 설정도 실험 변수로 기록**하는 것이 좋다. TensorFlow 사용 시에는 `prefetch(AUTOTUNE)`, `map(..., num_parallel_calls=AUTOTUNE)`, `interleave(..., num_parallel_calls=AUTOTUNE)`, `cache()`가 기본 최적화 조합이다. citeturn19view4turn19view5turn20view0

권장 설정을 표로 정리하면 다음과 같다.

| 항목 | 권장안 | 이유 |
|---|---|---|
| 분류 기준 입력 | 224 또는 모델 기본값 | 사전학습 가중치와 일치 |
| 해상도 탐색 | 224 → 192 → 160 | 가장 큰 속도 효과 검정 |
| 탐지 `imgsz` 탐색 | 640 → 512 → 448 | 탐지에서 대표적 속도 레버 |
| 리사이즈 보간 | 축소는 `INTER_AREA` | 축소 품질 안정 |
| 약한 denoise | Gaussian 3x3, sigma 0.8 | 비용이 낮음 |
| 점 잡음 데이터 | Median 3 | salt-and-pepper 대응 |
| 강한 denoise | NLM은 후순위 | CPU 비용 큼 |
| CLAHE | clip 2.0, tile 8x8 | 과한 대비 증폭 방지 |
| DataLoader | `num_workers` 2~8 탐색, `pin_memory=True` 시작 | 유휴시간 감소 후보 |
| GPU 측정 | `model.eval()` + `torch.inference_mode()` + synchronize | 정확한 추론 측정 |
| 배치 | batch=1 우선, batch=16 보조 | 지연 시간 중심 |

## 예상 결과와 해석

예상되는 가장 흔한 패턴은 다음과 같다. **해상도만 줄이는 실험**이 가장 큰 속도 개선을 만들고, 그 다음에 **크롭·종횡비 보존**이 정확도 손실을 줄이는 역할을 한다. 반면 denoise와 CLAHE는 “모든 데이터”에서 항상 좋은 것이 아니라, **노이즈가 많거나 저조도인 subset에서만 의미 있는 보정 효과**가 나타날 가능성이 높다. 이 예상은 OpenCV의 각 전처리 목적 설명, 학습형 리사이즈 연구, 그리고 속도·정확도 trade-off를 강조하는 Ultralytics benchmark 문서와 잘 맞는다. citeturn18view1turn18view2turn18view3turn7search15turn21view0

또 하나 예상해야 할 점은 **모델 순수 시간은 빨라졌는데 엔드투엔드 시간은 덜 줄거나, 오히려 늘어나는 경우**다. 예를 들어 fastNlMeansDenoising은 입력 품질을 높여 줄 수 있지만 전처리 시간이 길어져 전체 파이프라인에는 손해일 수 있다. 반대로 해상도 축소는 전처리 비용이 작고 모델 연산을 크게 줄이므로 보통 엔드투엔드에서도 이득이 난다. 이런 이유로 결과 해석은 반드시 **단계별 시간 분해**와 함께 해야 한다. citeturn18view2turn19view4turn20view0

아래 차트는 **설명용 예시**다. 수치는 실제 측정값이 아니라 보고서 형식을 보여 주기 위한 샘플이다.

```mermaid
xychart-beta
    title "예상 추론 시간 비교 예시"
    x-axis ["기준선","해상도 축소","축소+크롭","축소+Gaussian","축소+NLM"]
    y-axis "ms/image" 0 --> 35
    bar [28, 19, 16, 18, 31]
```

위 예시에서 해석 포인트는 단순하다. **해상도 축소**와 **축소+크롭**은 큰 속도 개선을 보이지만, **NLM**은 품질 회복 여지가 있어도 전처리 비용 때문에 전체 시간에서 손해가 날 수 있다는 뜻이다. 이는 heavy denoise를 전면 실험군이 아니라 **“노이즈가 심한 데이터 전용 후보”**로 두어야 하는 이유이기도 하다. citeturn18view2turn19view4

다음 그림은 정확도-속도 관계를 시각적으로 읽는 방법의 예시다.

```mermaid
quadrantChart
    title "정확도-속도 트레이드오프 예시"
    x-axis "느림" --> "빠름"
    y-axis "정확도 낮음" --> "정확도 높음"
    quadrant-1 "권장"
    quadrant-2 "정확하지만 느림"
    quadrant-3 "비추천"
    quadrant-4 "빠르지만 정확도 손실"
    "기준선": [0.35, 0.86]
    "해상도 축소": [0.68, 0.83]
    "축소+크롭": [0.77, 0.85]
    "축소+CLAHE": [0.70, 0.86]
    "축소+NLM": [0.22, 0.87]
```

실제 결과가 이와 비슷하게 나온다면, 가장 바람직한 해석은 **“속도와 정확도가 모두 괜찮은 우상단 후보를 채택”**하는 것이다. 대개는 **축소+크롭** 또는 **축소+약한 보정**이 그 위치로 갈 가능성이 높고, 데이터 품질이 안정적이면 **순수 해상도 축소** 하나만으로도 충분한 경우가 많다. 반대로 데이터가 매우 지저분하면 CLAHE나 약한 블러가 작은 입력의 정확도 하락을 막는 보조 역할을 할 수 있다. citeturn18view1turn18view3turn7search15turn12search0

## 리스크와 한계, 일정과 자원

이 프로젝트의 가장 큰 리스크는 **“속도 개선이 정확도 유지보다 먼저 앞서는 상황”**이다. 입력을 너무 줄이면 연산은 빨라지지만 작은 객체나 미세 질감이 사라질 수 있다. 탐지 과제에서는 작은 물체가 특히 취약하다. 또 ROI 크롭은 물체 위치가 안정적이거나 1차 검출기가 있어야 실무적으로 안전하다. 최근 ROI 선택과 dynamic tiling 연구는 특정 도메인에서는 픽셀 수를 크게 줄일 수 있음을 보여 주지만, 일반 목적 이미지 인식에 바로 적용될 만큼 단순한 해결책은 아니다. citeturn8search3turn8search5

두 번째 리스크는 **병목 위치를 잘못 해석하는 것**이다. 전처리 자체는 좋아졌는데 데이터 로딩이 느려서 효과가 안 보일 수 있고, 반대로 GPU는 빨라졌는데 CPU가 전처리로 바빠져서 전체 시간은 줄지 않을 수 있다. 그래서 본 프로젝트는 반드시 `decode`, `preprocess`, `H2D`, `forward`, `postprocess`를 나누어 기록해야 한다. PyTorch와 TensorFlow 모두 입력 파이프라인 최적화를 강조하는 이유가 여기에 있다. citeturn19view4turn20view0

세 번째 리스크는 **공정성 문제**다. 비교 실험에서 해상도, 배치 크기, precision, export format, threshold까지 한꺼번에 바꾸면 어떤 요소가 이득을 만들었는지 분리해 해석하기 어렵다. 따라서 1차 실험에서는 **배포 엔진과 precision을 고정**하고 전처리만 비교하고, 2차 실험에서만 ONNX/OpenVINO/TensorRT를 붙이는 것이 좋다. Ultralytics benchmark 문서도 export format에 따라 속도가 달라질 수 있다고 설명한다. citeturn21view0

권장 일정은 4주에서 6주다. 아래는 4주 압축안이다.

| 기간 | 마일스톤 | 산출물 |
|---|---|---|
| 1주차 | 환경 고정, 데이터 준비, 기준선 측정 | baseline 정확도/시간 보고 |
| 2주차 | 해상도 축소, 크롭, 종횡비 보존 실험 | 1차 최고 속도 후보 |
| 3주차 | denoise, CLAHE, noisy subset 검정 | 정확도 보정 후보 |
| 4주차 | 동일 인식률 조건 최종 선정, 문서화 | 최종 조합, 코드, 재현 로그 |

필요 자원은 아래 수준이면 시작 가능하다. 예산은 **지정 없음**이므로 보수적이고 실무적인 범위로 적었다. 금액은 예시 추정이다.

| 자원 항목 | 최소 구성 | 권장 구성 | 예산 메모 |
|---|---|---|---|
| 인력 | ML 엔지니어 1명 | ML 엔지니어 1명 + 데이터 지원 0.3명 | 내부 인력 활용 시 추가 예산 낮음 |
| 데이터 | ImageNet subset 또는 COCO subset | 전체 val split + noisy subset 별도 구성 | 오픈 데이터 우선 |
| 저장장치 | SSD 100GB 이상 | NVMe SSD 500GB 이상 | 데이터 캐시용 |
| CPU/RAM | 8코어 / 16GB | 12코어 이상 / 32GB 이상 | 전처리 병렬화용 |
| GPU | 보유 장비 사용 또는 클라우드 1장 | VRAM 12GB 이상 GPU 1장 | batch=1 위주면 중급 GPU도 가능 |
| 소프트웨어 | OpenCV, PyTorch, scikit-learn | TorchMetrics, Ultralytics, TensorBoard 추가 | 대부분 오픈소스 |
| 예산 | 지정 없음 | 월 수십만~수백만 원 수준 추정 | 클라우드 사용량에 좌우 |

최종 권장안은 다음 한 문장으로 요약할 수 있다. **첫 번째 배포 후보는 “해상도 축소 + 올바른 리사이즈 보간 + 병렬 입력 파이프라인”이고, 데이터 품질 문제가 드러날 때만 “약한 denoise 또는 CLAHE”를 추가하는 방식으로 가는 것이 가장 안전하다.** citeturn18view0turn19view4turn20view0

## 주요 참고문헌

핵심 논문으로는 Talebi와 Milanfar의 **Learning to Resize Images for Computer Vision Tasks**가 가장 직접적이다. 이 논문은 다운스케일 자체가 과제 성능에 큰 영향을 주며, 학습된 리사이저가 정확도 유지에 도움이 될 수 있음을 보였다. 최근에는 **Enhancing Image Classification through Adaptive Image Resizing** 같은 연구가 리사이즈 방식의 영향을 다시 강조했고, 의료 영상 도메인의 **LRET**는 큰 이미지에서도 구조 정보를 더 잘 보존하면서 효율을 높이는 방향을 제시했다. 노이즈 제거 배경으로는 **Blind2Unblind**와 최근 denoising survey를 참고할 수 있다. citeturn7search15turn12search0turn12search6turn7search4turn7search16

공식 문서로는 OpenCV의 `resize`, `cvtColor`, `GaussianBlur`, `fastNlMeansDenoising`, `CLAHE` 문서가 전처리 구현의 1차 기준이다. PyTorch 쪽은 `inference_mode`, `torch.cuda.synchronize`, event elapsed time, `DataLoader` 최적화 문서가 핵심이고, 한국어 튜토리얼의 `pin_memory`/`non_blocking` 안내도 실무적으로 유용하다. TensorFlow 사용 환경에서는 `tf.data` 성능 가이드를 권장한다. citeturn18view0turn18view1turn18view2turn18view3turn18view4turn19view0turn19view1turn19view2turn19view4turn19view5turn20view0

벤치마크와 데이터 기준으로는 MLCommons의 **MLPerf Inference** 문서가 속도와 정확도를 함께 보는 틀을 제공하고, Ultralytics의 benchmark/config/predict 문서가 실험 자동화와 `imgsz`, `conf`, `iou` 같은 실제 운영 파라미터의 의미를 잘 정리하고 있다. 데이터셋 근거로는 ImageNet 논문과 COCO 공식 문서를, 국내 공개 데이터 후보로는 AI Hub 포털을 참조하면 된다. 분류·탐지 정확도 지표는 scikit-learn과 TorchMetrics/COCO API 문서를 따라 구현하면 된다. citeturn22view0turn22view1turn21view0turn21view1turn21view2turn4search0turn4search7turn4search2turn13search0turn14search0turn14search1turn14search2turn13search4