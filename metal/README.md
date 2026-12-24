# GYEOL의 Metal 풀백 엔진

**방향 인용 예측**　[조건부 공간과 Fisher 계량](predictive/README.md)을 사용해 본문 주소로 대상 집단을 정하고 그 안에서 인용 논문을 찾는다. [무작위·시간순 8모델 비교](../RESEARCH.md#predictive)에서 산술 주소와 좌표의 기여를 측정했다.

**본문 압축과 미관측 인용**　[산술 주소와 Fisher 계량을 쓰는 Metal 엔진](arithmetic/README.md)은 본문으로 만든 주소를 조건으로 인용 확률을 학습한다. [arXiv 1만 편 결과](../RESEARCH.md#arxiv-flow)에서 같은 훈련망의 `mera2`, 계층형 MDL과 비교한다.

**arXiv 전문 실험**　[수식과 압축 규칙의 구조 비교](isomorphism/README.md)에서 별도 Metal 커널로 논문 쌍의 유사도와 후반부 예측 손실을 계산한다.

`pullback_metal`은 인용망에서 얻은 트리와 초기 배치를 사용해 축약 그래프 80회, 원래 해상도에서 기본 100회까지 위치를 갱신한다. 완성된 지도 좌표는 입력으로 읽지 않는다. `mera2`와 데이터 입력, 매칭, $R_3$ 초기화, 복원 시 미세 변위, 최종 좌표 정규화와 파일 형식을 공유한다.

**비교에서 달라지는 것**　두 단계의 운동 법칙과 계산 장치가 함께 달라진다. GPU 실험은 각 해상도에서 트리 친화도를 계산하고 단위 질량 또는 산술 연결 강도를 위치 비용으로 쓴다. 축약 간선은 기존 방식으로 선택하되 물리 계산에 적용하는 가중치는 그 해상도의 주소에서 새로 얻는다. `mera2`의 격자 밀도 압력, 원거리 FFT, 감쇠와 관성은 순수 풀백 운동에 포함하지 않는다. 선택 기능인 산술 밀도장은 기대 연결 강도에서 반발을 얻는다. [밀도장과 기하학적 엔트로피의 네 조건](FIELD_RESULTS.md)을 같은 풀백 계량에서 비교했다.

**최소 기술 길이 실험**　`metal_mdl`은 연결 수를 고려한 산술 정보 이득으로 가중치를 구한다. 축약 그래프에서 차원과 상대 길이를, 원래 그래프에서 출력할 시점을 선택한다. [수식과 재현 방법](./MDL.md) · [100만 편 결과와 조건부 압축 기여도](./MDL_RESULTS.md)

**질량과 계량 실험**　`metal_field`에서 출발해 움직임의 비용과 관계 계량의 지수를 각각 바꾼다. 두 단계 모두 밀도장을 켜고 엔트로피를 끈다. [100만 편 비교와 압축률](./GEOMETRY_RESULTS.md) · [실행 명령](#geometry-run) · [구현과 검증](#next-metric)

<a id="run"></a>

## 실행

프로젝트 루트에서 macOS의 Apple Clang과 Metal을 사용한다. 32개 스레드로 구성된 SIMD 그룹을 지원하는 기기가 필요하다. [빌드 스크립트](build.sh)는 커널 소스를 실행 파일에 포함한다. GPU를 사용할 수 없으면 오류를 보고하고 종료한다. 기본 C++ 빌드로는 기존 CPU 실행 모드를 계속 쓸 수 있다.

```bash
./metal/build.sh
python3 -m venv data-local/metal-env
data-local/metal-env/bin/python -m pip install numpy scipy
data-local/metal-env/bin/python -B metal/check.py
```

[원본 데이터 구성](../RESEARCH.md#build) 후 실행한다. 비교 스크립트는 입력 파일의 해시를 대조하고 기존 결과 폴더가 있으면 중단한다. 그래프에서 분야와 대분류는 좌표가 결정된 뒤에만 평가에 사용한다. 입력 디렉터리의 `nodes.bin`과 `adj.bin`만 연결하므로 다른 보조 파일은 실험에서 제외된다.

```bash
PY=data-local/metal-env/bin/python
"$PY" -B compare_mera2.py data-local/openalex/graph data-local/paired-field \
  --exe ./sim_metal_3d --modes mera2 metal_none metal metal_field metal_both --seeds 42 43 44 \
  --theta 0.75 --length 100 --steps 100 --mesh-step 0.25 --mesh-side 128
"$PY" -B metal/summarize.py --factorial --check-ties data-local/openalex/graph data-local/paired-field > data-local/field.csv
"$PY" -B compare_mera2.py data-local/openalex/graph data-local/fine-check \
  --exe ./sim_metal_3d --modes metal_fine --seeds 42
```

| 비교 스크립트 모드 | 축약 단계 | 원래 해상도 |
|---|---|---|
| `mera2` | 기존 CPU 물리 | 기존 CPU 물리 |
| `metal_none` | 풀백, 밀도장 끔, 엔트로피 끔 | 동일 |
| `metal` | 풀백, 밀도장 끔, 엔트로피 켬 | 동일 |
| `metal_field` | 풀백, 밀도장 켬, 엔트로피 끔 | 동일 |
| `metal_both` | 풀백, 밀도장 켬, 엔트로피 켬 | 동일 |
| `metal_plain` | Metal, 친화도 1 | Metal, 친화도 1 |
| `metal_shuffle` | Metal, 주소 순열 | Metal, 주소 순열 |
| `metal_fine` | 기존 CPU 물리 | Metal 풀백 |
| `metal_mdl_fixed` | D에서 친화도만 학습 | 3차원, 마지막 배치 유지 |
| `metal_mdl` | 정보 이득 친화도, 5개 후보 | D 계량과 정보 이득 친화도, 3개 시점 |

`metal_none`, `metal_mdl`, `metal_mdl_fixed`, 아래 A–D는 $\theta=0$으로 고정한다. 나머지 Metal 모드에서는 `--theta`를 적용한다. $\theta=0$에서도 진단용 $L_{\mathrm{pair}}$를 기록하며 에너지와 힘에 곱하는 계수는 0이다.

`runs.csv`에는 평가 점수, 벽시계 시간과 좌표 해시가 남는다. 각 실행의 `.bin` 파일은 `coords_3d.bin`과 동일한 형식이다. `-L1.csv`와 `-L0.csv`는 해당 단계의 에너지 변화, 이동 폭, 후퇴 횟수, PCG 반복 수, 상대 잔차, 하강 방향 내적과 RMS 이동량을 기록한다. 새 빌드는 밀도장 에너지 `field_energy`와 격자 밖 정점 수 `outside`도 남긴다. [네 조건의 결과](FIELD_RESULTS.md) · [앞선 실험](RESULTS.md)

<a id="geometry-run"></a>

### 질량과 계량을 바꾸는 네 조건 재현

같은 그래프에서 `mera2`와 아래 네 조건을 시드마다 한 번씩 실행한다. 배치가 끝난 뒤 각 축의 상위 0~16비트를 사용해 무방향 인용망의 [기록 길이](./COMPRESSION.md)를 추정한다. `--geometry`는 `--factorial`과 별개의 실험이다.

| 조건 | `compare_mera2.py` 모드 | 직접 실행의 마지막 두 인수 | 위치 비용 | 계량 분모 |
|---|---|---|---|---|
| A | `metal_field` | `unit 1` | $1$ | $q$ |
| B | `metal_curvature` | `unit 2` | $1$ | $q^2$ |
| C | `metal_strength` | `strength 1` | $d_i$ | $q$ |
| D | `metal_strength_curvature` | `strength 2` | $d_i$ | $q^2$ |

프로젝트 루트에서 위의 [Metal 빌드와 파이썬 환경 준비](#run)를 마친 뒤 실행한다. `OUT`과 해상도별 결과 CSV에는 기존 파일이 없는 새 경로를 지정한다.

```bash
set -e
PY=data-local/metal-env/bin/python
GRAPH=data-local/openalex/graph
OUT=data-local/paired-geometry
SDK="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [ ! -d "$SDK" ]; then SDK="$(xcrun --sdk macosx --show-sdk-path)"; fi
clang++ -isysroot "$SDK" -O3 -std=c++17 -Wall -Wextra metal/compression.cpp -o data-local/compression
python3 -B metal/test_compression.py data-local/compression
"$PY" -B compare_mera2.py "$GRAPH" "$OUT" --exe ./sim_metal_3d \
  --modes metal_curvature metal_strength metal_strength_curvature metal_field mera2 \
  --seeds 42 43 44 --theta 0 --length 100 --steps 100 --mesh-step 0.25 --mesh-side 128
"$PY" -B metal/summarize.py --geometry --check-ties --compression data-local/compression \
  --depths "$OUT/depths.csv" "$GRAPH" "$OUT" > "$OUT/summary.csv"
```

집계 시 입력과 결과 좌표의 해시, 실행 파일 해시의 일치, 질량과 계량 조합, 각 단계의 밀도장 설정·이동 횟수·에너지 감소와 선형계 잔차를 확인한다. 같은 시드의 L1 초기 인력과 장 에너지는 일치해야 한다. 로그 행렬식은 계량에 따라 달라진다. L0의 초기 위치에는 L1에서 각 조건이 이동한 경로가 반영된다.

동일 시간 비교에서는 시드 42를 고정하고 `--budget-seconds 60`을 사용한다. 그래프를 시뮬레이터에 읽은 후 축약 준비부터 시간을 잰다. 축약 단계 80회는 그대로 수행하고 원래 해상도에서 한 단계씩 마칠 때마다 경과 시간을 확인한다. 목표에 도달한 첫 단계에서 종료하므로 실제 배치 시간은 60초를 조금 넘을 수 있다. `layout_seconds`에는 이 시간을, `seconds`에는 메타데이터 계산과 출력까지 포함한 전체 시간을 기록한다. 시뮬레이션을 위해 실행하는 Metal 커널 준비도 배치 시간에 포함된다.

```bash
TIMED=data-local/geometry-60s
"$PY" -B compare_mera2.py "$GRAPH" "$TIMED" --exe ./sim_metal_3d \
  --modes mera2 metal_field metal_curvature metal_strength metal_strength_curvature \
  --seeds 42 --steps 1000 --budget-seconds 60 --theta 0 --length 100 --mesh-step 0.25 --mesh-side 128
"$PY" -B metal/summarize.py --geometry --check-ties --compression data-local/compression \
  --depths "$TIMED/depths.csv" "$GRAPH" "$TIMED" > "$TIMED/summary.csv"
```

`--steps`는 시간 목표를 둔 실행에서도 원래 해상도의 최대 반복 수다. 설정한 횟수를 먼저 소진하면 비교 스크립트는 해당 실행을 시간 비교 표본에 포함하지 않고 오류를 보고한다.

시드 42의 같은 범위 XY 투영은 아래와 같이 만든다. 그림을 그릴 때만 Pillow와 macOS의 Apple SD Gothic Neo 글꼴을 쓴다.

```bash
"$PY" -m pip install Pillow
"$PY" -B metal/plot.py "$OUT/mera2-42.bin" "$OUT/metal_field-42.bin" \
  "$OUT/geometry-xy.png" --seed 42 --geometry "$OUT/metal_curvature-42.bin" \
  "$OUT/metal_strength-42.bin" "$OUT/metal_strength_curvature-42.bin"
```

### 직접 실행

전체 파일을 만들 때는 아래처럼 빈 작업 폴더를 준비한다. 실행 파일은 지정한 디렉터리에 출력 파일을 쓴다. 아래 명령은 비교 스크립트의 `metal_field`와 같은 조건이다. `pullback_metal`에서 선택 인수를 생략한 기본값은 밀도장 끔, $\theta=0.75$다.

```bash
WORK=$(mktemp -d "$PWD/data-local/metal-map.XXXXXXXX")
ln -s "$PWD/data-local/openalex/graph/nodes.bin" "$WORK/nodes.bin"
ln -s "$PWD/data-local/openalex/graph/adj.bin" "$WORK/adj.bin"
./sim_metal_3d "$WORK" 9999999 195 pullback_metal 42 60 0.45 0.45 28 100 0 100 tree field 0.25 128 unit 1
```

기존 명령 형식과 호환하기 위해 처음의 정점 한도와 195는 유지한다. 여기서는 연결된 정점 전체와 축약 80회를 쓴다. 시드 42 다음 세 수는 기존 물리 설정이며 순수 Metal 계산에는 쓰지 않는다. 28은 축약 간선 표본의 목표 차수, 다음 100은 원래 해상도에서 허용할 갱신 횟수다. 그다음 세 값은 $\theta$, 특성 길이 $\ell$, 친화도 방식(`tree`, `plain`, `shuffle`)이다. `field`를 붙이면 밀도장이 켜진다. 그 뒤의 두 인수는 격자 간격과 한 축의 격자점 수다. 기본값은 0.25와 128이다. `field`부터 끝까지 생략하면 밀도장을 끈다. `128` 뒤에 질량(`unit` 또는 `strength`)과 관계 계량의 지수(`1` 또는 `2`)를 지정한다. 생략하면 `unit 1`을 쓴다. 두 항을 함께 켜려면 위 명령의 `0 100 tree field`를 `0.75 100 tree field`로 바꾼다. `pullback_fine`은 축약 단계에서 기존 물리 설정을 사용한다.

## 실제로 적분하는 식

[연구 기록의 풀백 계량](../RESEARCH.md#pullback)을 일반화해 $W_e=a_e r_e r_e^\top/q_e^p$로 둔다. 기본값은 $p=1$, $m_i=1$이다. $G$의 대각 블록과 정점별 역행렬을 다음처럼 둔다.

```math
D_i=m_i I_3+\sum_{e\ni i} W_e,\quad C_i=D_i^{-1},\quad
p_{ie}=\frac{a_e}{q_e^p}r_e^\top C_i r_e
```

```math
L_{\mathrm{pair}}=\sum_i\log\det D_i+
\sum_{e=(i,j)}\log(1-p_{ie}p_{je})
```

```math
\mathcal F_{\mathrm{pair}}=E_A+\eta U-\frac{\theta}{2}L_{\mathrm{pair}},
\qquad G(x)u=-\nabla\mathcal F_{\mathrm{pair}},\qquad x_{k+1}=x_k+\Delta t\,u
```

$\eta\in\{0,1\}$은 밀도장 스위치다. $L_{\mathrm{pair}}$는 하나의 간선을 여러 번 왕복하는 효과를 합산한다. 독립된 두 정점에서는 정확하고, 여러 간선을 거치는 닫힌 경로는 생략한다. 따라서 실제 로그 행렬식과의 오차가 있다. 기존 128개 정점 부분 그래프 12개에서 $\ell=100$일 때 기울기 상대 오차 중앙값은 1.66%였다. 전체 100만 편에서의 근사 오차는 아직 모른다.

밀도장을 끄고 단위 질량을 사용할 때 중첩 근처의 유효 에너지는 2차항이 $(1/2-\theta)\sum_e a_e\lVert r_e\rVert^2$이다. 따라서 $\theta>1/2$이면 연결된 정점을 전부 겹친 상태는 간선이 벌어지는 변위에 대해 불안정하다. 정확히 겹치면 힘은 0이다. $R_3$ 초기화와 복원 변위를 유지한 이유 중 하나다. 이 조건은 서로 다른 군집의 위치나 크기를 보장하지 않는다.

<a id="field"></a>

### 관측한 인용과 기대 강도에서 같은 식으로 두 힘 얻기

간선에는 $A_{ij}=a_{ij}$, 비간선에는 $A_{ij}=0$을 둔다. 산술 가중 연결 강도 $d_i=\sum_j A_{ij}$, $S=\sum_i d_i$를 각 해상도에서 한 번 계산한다. 양 끝점을 독립적으로 $d/S$에서 뽑는 기준으로 $P_{ij}=d_i d_j/S$를 둔다. 대각을 포함하면 행합은 $d_i$다. 실제 에너지 합은 $i<j$만 쓴다. 강도 0인 정점은 장에 기여하지 않는다.

인력의 간선당 단위 비용 $\tfrac12\log q$를 음의 로그 유사도로 읽으면 커널은 $K=q^{-1/2}$이다. 공간이 암시하는 강도를 $M_{ij}=P_{ij}K_{ij}$로 정하고 일반화 KL 발산을 전개한다.

```math
\sum_{i<j}\left(A_{ij}\log\frac{A_{ij}}{M_{ij}}-A_{ij}+M_{ij}\right)
= E_A + \underbrace{\sum_{i<j}\frac{d_i d_j}{S\sqrt{q_{ij}}}}_{U} + \text{const}.
```

$A_{ij}=0$인 쌍도 $M_{ij}$만큼 기여한다. 이 선택으로 관측 간선의 인력과 모든 쌍의 반발 사이의 비중이 결정된다. 강도 모형과 발산은 연구 가정이다. $d_i$는 모든 밀도장 조건에서 장의 원천으로 쓰고 C·D에서는 운동의 질량에도 쓴다.

```math
\phi(y)=\sum_j\frac{d_j}{\sqrt{1+\lVert y-x_j\rVert^2}},\quad
-\Delta\phi=4\pi\rho,\quad
\rho(y)=\frac{3}{4\pi}\sum_j\frac{d_j}{(1+\lVert y-x_j\rVert^2)^{5/2}}
```

```math
F_i^U=-\frac{d_i}{S}\nabla\phi(x_i)
=\sum_{j\ne i}\frac{d_i d_j}{S}\frac{x_i-x_j}{q_{ij}^{3/2}}.
```

장 하나로 가까운 곳의 겹침 비용과 먼 곳에서 거리 제곱에 반비례하는 반발이 생긴다. 서로 다른 연결 성분도 같은 장에 기여한다. 인력이 없는 성분 사이의 거리는 계속 커질 수 있다. 단위 질량에 장을 켠 경우 $D=\mathrm{diag}(d)$, $L_A=D-A$라 두면 완전 중첩 부근의 선형화는 $\dot X=(A-P+2\theta L_A)X$다. 이때 $\theta=0$이어도 $A-P$의 양의 고유방향은 성장한다. 이 국소 분석만으로 유한한 평형이나 분야 분리도를 보장할 수 없다.

### GPU에서 장을 계산하는 법

- [호스트 코드](field.inc)는 각 해상도마다 배정된 간선의 친화도를 합산한 뒤 커널 스펙트럼과 자기 상호작용 보정에 쓸 표를 FP64로 준비한다. 매 시도에서 CPU가 격자 칸별 정점 번호를 정렬한다. [Metal 커널](field.metal)은 128개씩 묶어 고정 순서로 밀도를 합산한다. 부동소수점 아토믹 연산을 쓰지 않는다.
- 기본 물리 격자는 $128^3$, 간격은 $h=0.25$다. 5차 B-스플라인으로 각 정점의 $d_i$를 이웃 $6^3$개 격자점에 분배한다. 이 격자에 담는 값은 점 원천의 가중치다. 위의 매끄러운 $\rho$를 다시 적용하면 중복 평활화가 생긴다.
- 각 축의 길이가 두 배가 되도록 0을 채운 $256^3$ 격자에서 GPU가 3차원 FFT, 스펙트럼 곱과 역변환을 수행한다. 물리 영역 안에서 반대쪽 경계가 맞닿지 않는다. 분배와 보간의 평활화 효과를 보정하기 위해 축별로 $[(66+52\cos\omega+2\cos 2\omega)/120]^2$로 커널 스펙트럼을 나눈다.
- 분배 행렬을 $W$, 격자 커널을 $K_h$라고 하면 실제 상호작용 행렬은 $W^\top K_hW$다. 같은 스플라인과 그 도함수로 에너지와 힘을 구한다. 대각 자기 에너지와 해당 미분을 함께 제거한다. 매 후보 위치에서 $U$를 다시 계산하고 수락된 위치의 힘만 다음 선형계에 넣는다.
- 기본 격자에서 세 축 중 하나라도 $[-61.5h,61.5h)$를 벗어나면 해당 정점이 포함된 쌍의 에너지와 힘을 GPU에서 직접 합산한다. 좌표를 자르거나 반대편으로 보내지 않는다. 격자 근사와 직접 계산 사이에 작은 오차 차이가 생길 수 있다. 격자 밖 정점이 $b$개라면 추가 연산량은 $O(bN)$이며, 많아지면 이 경로가 병목이 된다. `--mesh-side 64`를 주면 격자 내부가 $[-29.5h,29.5h)^3$로 줄어든다. `--mesh-step`으로 간격을 바꾸면 물리 영역 크기와 근사 오차도 함께 변한다.

### 연산과 검증

1. [GPU 커널](pullback.metal)의 첫 순회가 $D_i$와 역행렬, 인력 에너지와 대각 로그 행렬식을 계산한다. 두 번째 순회가 간선 보정과 $C_i$의 위치 의존성에 따른 미분 계수를 모은다. 세 번째 순회가 인력과 엔트로피 기울기를 합친 힘을 계산한다. 같은 GPU 버퍼를 다음 단계에서도 사용한다.
2. 전역 행렬을 생성하지 않고 $Gv$를 적용한다. 각 간선의 기여는 $a_er_e[r_e^\top(v_i-v_j)]/q_e^p$이다. 블록 전처리 공액경사법의 초기값은 $D^{-1}F$다. GPU에서 네 번 반복할 때마다 $Gu-F$를 새로 계산한다. FP32 상대 잔차가 $10^{-4}$ 이하면 종료하고 80회까지 도달하지 못하면 실패를 보고한다.
3. [호스트 코드](pullback.mm)가 간격 0.05로 시작한다. GPU에서 후보 좌표와 에너지 항을 계산하고 부분합을 CPU에서 FP64로 마무리한다. 에너지가 엄격히 감소하고 감소량이 $10^{-4}\Delta t\,F^\top u$ 이상이어야 수락한다. 거절하면 간격을 반으로 줄여 원래 좌표에서 재시도한다. 수락 후에는 최대 1까지 1.4배 늘린다.
4. 상대 감소량이 $10^{-6}$ 미만이고 RMS 이동이 $10^{-5}$ 미만인 상태가 연속 세 번이면 `converged`다. RMS 속도가 $10^{-7}$ 이하면 `stationary`다. `budget`은 정해진 횟수 소진, `time_limit`은 지정한 배치 시간 도달, `line_search_limit`은 24회 연속 거절을 의미한다. 세 경우 모두 수렴으로 판정하지 않는다.
5. [독립 검사](check.py)는 작은 그래프에서 FP64 밀집 계량과 중앙차분 기울기를 이용한다. 두 종류의 GPU 작업 분배, 고립 정점, 회전과 평행이동, 정지 상태, 임계값 전후 두 정점의 운동을 확인한다. 밀도장을 켜면 직접 합산한 모든 쌍의 에너지와 대조한다. 두 격자 크기, 격자 안팎의 상호작용과 한 칸에 정점 137개가 들어간 경우도 검사한다. 모델 근사 오차와 이산 적분 및 FP32 오차를 별도로 판단해야 한다.

### 메모리와 확장 범위

트리 주소순으로 정렬하고 이웃의 32비트 항목에서 상위 5비트는 공유 깊이, 하위 27비트는 이웃 번호로 사용한다. 양방향 CSR로 정점마다 자신의 결과만 쓴다. 차수 16 미만은 한 스레드가 계산하고 나머지는 SIMD 그룹 32개 스레드가 나누어 계산한다. 주소 섞기 대조군도 저장 순서는 유지한다.

100만 편 실험의 원래 해상도에서 Metal 공유 버퍼 요청 합은 밀도장을 끄면 345.64 MB, 켰을 때는 격자에서 실제 사용한 칸에 따라 달라진다. 로그의 `final_shared_bytes`는 마지막까지 확장한 버퍼를 반영한다. CPU 트리와 원본 그래프, 출력 계산 등의 메모리는 별도다. 현재 단일 레벨은 27비트 정점 번호와 32비트 오프셋 범위에 제한된다. 전체 OpenAlex 확장에는 블록별 번호, 경계 이웃의 일관된 합산, 대규모 입력 스트리밍이 추가로 필요하다.

<a id="next-metric"></a>

## 질량과 계량을 GPU에 적용하는 방법

[수식 유도](../ROADMAP.md#metric)에서 얻은 관계 계량으로 운동 비용을 바꾸며, 고정된 좌표에서 네 조건의 인력과 밀도장 반발은 같다. 기하학적 엔트로피는 계수가 0이라 힘과 에너지에 기여하지 않는다. 로그 행렬식은 진단을 위해 기록한다.

```math
w_F=\frac{A_{ij}}{q_{ij}},\qquad w_G=\frac{A_{ij}}{q_{ij}^p},\qquad
W_{ij}=w_G r_{ij}r_{ij}^\top
```

```math
(Gv)_i=m_i v_i+\sum_{j\sim i}W_{ij}(v_i-v_j),\qquad
D_i=m_i I_3+\sum_{j\sim i}W_{ij},\qquad C_i=D_i^{-1}
```

- [옵션](./pullback.hpp)과 [명령행](../sim_cosmic_3d.cpp)에서 위치 비용과 지수를 정한다. [호스트](./pullback.mm)는 L1·L0 각각에서 선택한 값으로 커널을 컴파일한다. `prepare`가 채운 `Points` 버퍼의 네 번째 성분 $d_i$를 재사용한다. [장 계산](./field.inc)에서 `mass`는 모든 정점의 합 $S$다.
- [커널](./pullback.metal)의 `Force`는 $w_F$로 인력을, `Metric`과 `Blocks`는 $w_G$로 계량과 전처리기를 계산한다. 두 곳 모두 같은 $m_i$를 사용한다. `Pairs`에도 $w_G$를 쓰며 엔트로피의 위치 미분은 $q^{-p}$의 도함수에 맞춘다. [밀도 분배와 FFT](./field.metal)는 그대로 유지한다.
- 고립점은 힘이 0이므로 단위 대각 블록으로 고정한다. 모든 점이 같은 위치에 있으면 정확한 힘은 0이다. 이때 격자의 반올림 오차로 위치가 바뀌지 않도록 $U=\sum_{i<j}d_id_j/S$를 직접 계산하고 `stationary`로 종료한다.
- [독립 검사](./check.py)는 A–D와 엔트로피를 다시 켠 경우를 FP64 밀집 선형계와 중앙차분으로 대조한다. C·D에서는 작은 그래프의 모든 간선 강도를 두 배로 해도 속도가 유지되는지 확인한다. [압축 검사](./test_compression.py)는 작은 그래프의 모든 정점 쌍과 정확한 정수 조합 수를 사용한다.
- 주소만 바꾸려면 직접 실행 명령에서 `tree`를 `plain` 또는 `shuffle`로 바꾸고 새 작업 폴더를 지정한다. 비교 스크립트의 `metal_plain`과 `metal_shuffle`은 밀도장을 끈다. A–D의 본실험은 모두 `tree`를 사용했다.
