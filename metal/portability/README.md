# 저장소가 달라져도 압축에 유용한 관계가 인용을 설명하는가?

[관계 지도](https://foldablezombie.github.io/GYEOL/repositories.html) · [측정값](results/metrics.csv) · [표본 수](results/sources.csv) · [식별자와 해시](results/manifest.tsv) · [구간 추정](results/intervals.csv) · [계산 시간](results/performance.csv) · [자료군별 처리량](results/source_speed.csv) · [측정 기록](results/timing.json)

## 서로 다른 세 가지 질문

1. **저장**　추출한 원문 전체를 무손실로 기록할 때 다른 논문을 참조하면 몇 바이트가 줄어드는가?
2. **예측**　관측한 본문 앞부분으로 고른 이웃이 뒷부분과 인용을 얼마나 설명하는가?
3. **일반화**　다른 저장소의 논문만 검색할 때, 대상 저장소를 학습에서까지 빼면 얼마나 달라지는가?

자료군마다 언어·분야·연도·출판 관행·추출기가 함께 달라진다. 자료군 차이를 단일 요인의 인과 효과로 해석할 수 없다.

## 입력과 분할

| 자료군 | 편수 | 저장 대상과 인용 출처 |
|---|---:|---|
| [arXiv](../emergence/) | 10,000 | 기존 N 실험의 추출 전문. 기존 arXiv 내부 인용과 OpenAlex 참고문헌 |
| [PMC](../transfer/) | 12,000 | 기존 O 실험의 여섯 분야 JATS 추출 전문. OpenAlex 참고문헌 |
| [Common Pile peS2o](https://huggingface.co/datasets/common-pile/peS2o) | 12,000 | 첫 번째로 선택한 0001 파일에서 완결된 JSON 행의 text. 공개 URL에서 추출한 DOI 등에 연결된 OpenAlex 참고문헌 |
| [ACL-OCL](https://huggingface.co/datasets/WINGNUS/ACL-OCL) | 3,000 | 2013~2021년 ACL·EMNLP 일부. 제목·초록·본문·후주·서지 제목을 결합. 서지 제목 일치와 OpenAlex 참고문헌 |
| [DHQ](https://github.com/Digital-Humanities-Quarterly/dhq-journal) 및 [Janeway 기반 학술지](https://www.openlibhums.org/journals/) | 3,000 | 디지털 인문학·언어학·문학·건축사 등 여러 학술지의 TEI·JATS에서 제목, 찾을 수 있는 초록, 본문과 후주를 추출. 서지 제목 일치와 OpenAlex 참고문헌 |

원문 압축 대상은 각 공급자가 제공한 텍스트 또는 위 방식으로 추출한 UTF-8 스트림이다. PDF 파일, 이미지, XML 태그, 저장소 자체의 압축 포맷은 평가 바이트에서 제외한다. 자료군 간 형식 차이 자체가 압축률에 영향을 준다. 다운로드한 원문과 API 응답은 로컬에만 둔다.

DHQ는 article, case study, field report를, Janeway는 research-article과 review-article을 포함한다. 새 논문은 연도와 제목이 있고 본문이 6,000자 이상이며 정리 후 4,000 B 이상이어야 한다. peS2o에서 원출처가 PubMedCentral, Arxiv, ACL로 표시된 문서를 건너뛴다. 기존 22,000편을 우선 유지하며 새 문서의 ID, 확인 가능한 DOI·OpenAlex ID, 정규화 제목, 원문과 정리된 본문의 해시를 이미 채택한 문서와 대조한다. 기존 자료에서 연도 경계 양쪽에 제목이나 식별자가 일치하는 경우 평가 쪽 문서를 예측 집계에서 제외한다. 원문 저장에는 모두 포함한다. 비슷한 판본과 누락된 식별자가 남을 수 있다.

**2017년까지**의 자료로 문법과 통계를 추정하고 **2018년 이후** 논문에서 본문 앞 75% 바이트만 공개한다. 기존 O2를 이 기준으로 다시 학습한다. 예전 O 실험은 연도와 후보가 달라 직접 비교할 수 없다. arXiv는 식별자의 연도, 나머지는 제공된 출판 연도를 쓴다. 최신 공개 데이터의 본문과 인용을 과거 기준으로 나눈 후향적 검증이다. 당시 배포된 판본을 고증하지는 않았다.

모델 입력에서 구조화된 참고문헌, 정답 간선, 저장소명, 학문 분류를 뺀다. URL·DOI·일부 인용 번호를 가리고 관측 영역에서 균등하게 최대 8개 구간을 각 1,024 B씩 취한다. peS2o는 제목을 포함한 비구조화 본문에서 References 또는 Bibliography가 한 줄을 차지하면 그 뒤를 가린다. 본문 속 저자명, 인용 표현, 자동 추출 오류가 단서가 될 수 있다. 구조화된 서지 제목은 20자 이상의 정규화 결과가 후보 하나에만 일치할 때 쓴다. OpenAlex 응답은 DOI 또는 정규화 제목을 이용해 대조한다. arXiv는 DOI 묶음에서 유일한 부분 제목 일치도 허용한다. 정답은 출처별로 포괄률이 다르고, 참조가 연결되지 않은 경우를 오답으로 만들지 않는다.

## 모델

| 모델 | 관측 자료에서 이웃을 고르는 규칙 |
|---|---|
| O2 | 기존 가역 이진 문법을 원래 문자로 다시 학습. 로그 빈도 × 역문서빈도의 코사인 |
| P0 | 바이트를 10개 유형으로 나눠 인접 쌍 100개 빈도를 정규화하고 제곱근 내적 |
| P1 | ASCII 대문자를 소문자로 바꾸고 숫자·공백·기호의 연속 구간을 공백 하나로 정규화한 뒤 문법을 다시 학습 |
| P2 | P1의 문법에서 전체 배경 빈도를 넘어선 반복의 정보량을 사용 |
| P3 | P2의 배경을 과거 자료의 문자 유형 분포에서 얻은 문체 집단 8개별로 추정 |
| P4 | O2·P0~P3가 제시한 첫 이웃 각각으로 보이는 구간을 압축해 가장 짧은 모델의 순위 전체를 채택. 동률은 표의 순서 |
| P5 | P3의 양수 이웃 상위 32편을 새 좌표로 삼아 코사인 검색. 과거 문서의 자기 자신은 제외 |
| P6 | P5의 좌표를 확률로 정규화하고 제곱근 내적을 사용. 피셔–라오 거리와 순위가 같다 |
| P7 | P6에서 반복 사용하는 각 좌표의 제곱근을 한 번 계산한 뒤 공유 |

문법은 과거 논문마다 최대 1,024 B를 사용한다. [사전 구성](../emergence/grammar.cpp)과 [기존 O2 가중치](../transfer/search.py)를 공유한다. P2와 P3은 관측 빈도 f가 배경 기대 빈도 μ보다 크고 μ가 양수일 때만 다음 값을 쓴다.

$$
w=\log(1+f\log(f/\mu)-f+\mu)\log\frac{1+n}{1+\mathrm{df}}
$$

문법 검색은 최대 192개 성분을 유지한다. P3의 문체 분할은 분산이 큰 문자 유형 축의 중앙값으로 세 번 분할한다. 표본 수, 연도, 문법 사전 상한, 구간 길이, 문체 집단 수와 이웃 수는 실험 설계에서 정한 값이다.

## 측정과 해석

- **전체 저장**　과거 문서는 개별 Zstandard 3으로 저장한다. 이후 문서는 단독 압축과 첫 이웃의 전문을 사전으로 쓰는 압축 중 짧은 것을 택한다. 4 B 길이의 상위 비트가 참조 여부이고 참조 ID는 2 B다. 매 프레임을 복원해 원문과 대조하고 크기를 합산한다. 복원에는 과거 문서와 참조 번호만 필요하다. 검색 모델의 저장비는 포함하지 않는다. 원문 전체를 보고 선택하는 저장 이득과 앞부분만 보고 선택하는 예측 이득을 구별한다.
- **조건부 순이득**　뒷부분을 자신의 앞부분만으로 압축한 길이를 B, P0 이웃을 더한 길이를 S, 평가 모델 이웃을 더한 길이를 K, 둘을 더한 길이를 SK로 쓴다. 앞부분은 항상 사전의 끝에 두고 이웃 두 편은 두 순서의 비용을 평균한다. 같은 ID는 한 번만 쓴다. 참조마다 2 B를 포함하며 손해가 나도 유지한다. 문체의 추가 이득은 K−SK, 본문 관계의 추가 이득은 S−SK, 공동 이득은 B−SK이다. 문체와 지식은 관측 가능한 대리 지표다. 두 조건부 이득의 합은 공동 이득과 다를 수 있다. P0는 두 이웃이 같아 조건부 이득이 모두 0이다.
- **인용**　후보에 정답이 하나 이상 있는 논문별로 정답 중 상위 10편에 포함된 비율과 첫 적중 순위의 역수를 평균한다. 10위 안에 없으면 두 값은 0이다. 인용이 많은 몇 편이 전체 평균을 좌우하지 않도록 논문별 가중치를 동일하게 둔다. 신뢰구간은 같은 논문을 짝지어 1,024회 복원 추출한 백분위 95% 구간이다. 표본 20편 미만은 구간을 생략한다. 문헌 간 의존성과 다중 비교는 보정하지 않았다.
- **일반화**　mixed는 전체 학습·전체 후보, restricted는 전체 학습·타 자료군 후보, omitted는 해당 자료군을 빼고 문법·문체·관계망을 재학습한 타 자료군 후보 조건이다. 마지막 두 조건은 평가 문서와 후보 및 인용 정답이 같다. P4는 조건별로 관측 구간의 비용을 다시 비교한다. P5~P7의 restricted에서는 기존 관계 좌표를 유지한 채 최종 후보만 제한한다. 저장소 간 정답이 희소하면 압축 결과와 인용 결과의 근거 크기가 크게 다를 수 있다.
- **계산**　Apple Metal로 문자 유형 내적과 희소 역색인 누산을 실행한다. 512편 이하로 나누고 2²⁴ 배 고정소수점 누산 후 CPU에서 동점일 때 낮은 문서 번호를 우선한다. 양수 점수만 채택한다. 각 검색에서 최대 17개 행의 전체 상위 32개와 타 자료군 상위 10개를 CPU 배정밀도 결과와 비교한다. P6·P7은 통합 실험에서 각 배치의 첫 실행을 빼고 5회 실행의 합산 시간 중앙값을 쓴다. 나머지는 단회다. 통합 학습은 단독으로 실행했다. 다섯 제외 실험은 두 묶음으로 병행해 실행했으므로 소요 시간에 작업 간 경합이 반영된다. 시간 차이가 작은 경우 기기 상태에 민감하다.
- **시간 범위**　performance.csv의 gpu_ms는 해당 단계만, gpu_total_ms는 선행 GPU 검색까지 합한 값이다. P4의 추가 선택은 CPU다. P5~P7에는 P3가 필요하다. source_speed.csv는 평가 문서 검색 시간과 공통 과거 관계망 시간을 분리한다. P7의 일괄 제곱근 계산은 첫 배치에 들어간다. 원문 처리·압축·순위 추출·파일 입출력은 GPU 시간에서 제외한다. 검색 경과 시간에는 반복 측정이 포함된다.

## 재현

저장소 루트에서 macOS Metal, Xcode 명령줄 도구와 기존 실험의 Python 환경을 사용한다. 실험 환경은 Python 3.9.6, numpy 2.0.2, scipy 1.13.1, zstandard 0.25.0, aiohttp 3.13.5다. 기존 arxiv-n1의 raw와 input, arxiv-t1의 base, arxiv-pred/viewer/papers.json, oa-o1의 raw·rows.json·articles·accepted가 있어야 한다. 자료는 data-local/experiments 아래에 둔다. OpenAlex 키는 환경 변수 OPENALEX_API_KEY 또는 로컬 .openalex_key로만 읽는다.

~~~sh
mkdir -p data-local/experiments/multi-p1
cp metal/portability/results/manifest.tsv data-local/experiments/multi-p1/frozen.tsv
cp metal/portability/results/targets.tsv data-local/experiments/multi-p1/
bash metal/portability/run.sh fetch
bash metal/portability/run.sh prepare
bash metal/portability/run.sh fit
bash metal/portability/run.sh evaluate
~~~

fetch는 원문 후보를 수집한다. targets.tsv는 표본 목록의 0부터 시작하는 행 번호로 평가 인용 간선을 고정한다. 새 인용 그래프를 만들려면 targets.tsv를 생략하고 prepare 전에 bash metal/portability/run.sh links를 실행한다. 로컬에 이미 있으면 해당 단계를 건너뛸 수 있다. frozen.tsv는 이번 표본과 원문 해시를 고정한다. 파일을 생략하면 가용 후보에서 다시 추출한다. 사이트 변경, 원문 교체, OpenAlex 갱신으로 가용 원문과 인용 그래프가 달라질 수 있다. 로컬 오프라인 지도는 data-local/experiments/arxiv-pred/repositories.html에 생성된다.
