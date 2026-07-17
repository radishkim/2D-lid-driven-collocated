# 2D Lid-Driven Cavity: Collocated Grid Draft

동일한 cell center에 `u`, `v`, `p`를 저장하는 유한체적 기반의 2차원
비압축성 cavity solver 초안입니다. 압력 checkerboard mode를 억제하기 위해
Rhie–Chow face interpolation을 사용하며, pressure-correction Poisson 방정식은
`sor`, `dct`, `multigrid` 중 하나로 풀 수 있습니다.

## 실행

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest -q
python scripts/run_cfd.py dct --re 100 --nx 64 --ny 64
python scripts/plot_results.py results/data/solution_Re100_64x64_dct.npz
```

Poisson solver만 바꾸려면 다음처럼 실행합니다.

```powershell
python scripts/run_cfd.py sor --re 100
python scripts/run_cfd.py dct --re 100
python scripts/run_cfd.py multigrid --re 100
```

`nx`, `ny`는 ghost cell을 제외한 실제 control-volume 수입니다. 따라서 `u`,
`v`, `p` 배열 크기는 `(nx+2, ny+2)`입니다.

## 알고리즘

한 time step의 순서는 다음과 같습니다.

1. 이전 step의 보정된 face flux로 conservative convection을 계산합니다.
2. cell center에서 pressure gradient, convection, diffusion을 사용해
   `u*`, `v*`를 explicit Euler로 예측합니다.
3. Rhie–Chow 보간으로 예측 face velocity를 만듭니다.
4. `laplacian(phi) = div(Uf*) / dt`를 풉니다.
5. cell velocity와 face velocity를 같은 `phi`로 보정합니다.
6. `p <- p + phi`로 압력을 갱신하고 평균 압력을 0으로 고정합니다.

코드에서 사용하는 x-face Rhie–Chow 식은 다음 형태입니다.

```text
u_f* = 0.5 (u_P* + u_E*)
       + dt [0.5 ((dp/dx)_P + (dp/dx)_E) - (p_E-p_P)/dx]
```

cell predictor에 이미 포함된 보간 pressure gradient를 되돌린 뒤, 두 인접
압력의 compact gradient를 넣는 식입니다. checkerboard pressure는 cell의
중앙차분 gradient에서 사라질 수 있지만 `(p_E-p_P)/dx`에서는 사라지지 않기
때문에 face mass flux가 pressure oscillation을 감지합니다.

연속방정식은 cell-centered velocity의 중앙차분이 아니라, 다음 face flux
발산으로 평가합니다.

```text
div(Uf) = (u_e-u_w)/dx + (v_n-v_s)/dy
```

## Poisson solver

- `dct`: cell-centered homogeneous-Neumann Laplacian의 고유값을 DCT-II로
  직접 역산합니다. 직사각형 균일격자에서 가장 빠르고 정확한 기준 solver로
  쓰기 좋으며 SciPy가 필요합니다.
- `sor`: lexicographic SOR입니다. 구현은 단순하지만 격자가 커질수록 느립니다.
  `sor_omega`는 반드시 `0 < omega < 2` 범위에서 조정하십시오.
- `multigrid`: weighted-Jacobi smoother, block-average restriction, bilinear
  prolongation을 사용하는 geometric V-cycle 초안입니다. 짝수 및 홀수 격자를
  처리하지만, 성능 연구에는 level별 residual과 transfer operator를 더 엄밀히
  조정하는 것이 좋습니다.

세 방법 모두 pure Neumann 문제의 compatibility condition을 만족하도록 RHS의
평균을 제거하며, pressure null space를 없애기 위해 해의 평균도 제거합니다.

## 경계조건과 격자

- 모든 물리량은 cell center에 저장합니다.
- 각 방향에 ghost cell 한 겹을 둡니다.
- 위 벽: `u_wall = u_lid`, `v_wall = 0`.
- 나머지 벽: no-slip, no-penetration.
- pressure와 pressure correction: 모든 벽에서 homogeneous Neumann.
- 벽을 통과하는 face velocity는 정확히 0으로 둡니다.

## 파일 구조

```text
src/lid_driven/
    config.py          설정과 격자 간격
    grid.py            collocated field 생성
    boundary.py        velocity/pressure ghost-cell 조건
    operators.py       momentum, Rhie-Chow, divergence, projection
    solver.py          time-marching loop
    poisson/
        base.py        solver dispatch
        dct.py
        sor.py
        multigrid.py
scripts/
    run_cfd.py
    plot_results.py
tests/
```

## 다음 단계와 주의사항

이 코드는 검증 가능한 출발점이며 고 Reynolds 수용 완성품은 아닙니다.

- momentum은 현재 explicit Euler와 central convection입니다. 높은 Reynolds
  수에서는 작은 `dt`가 필요하고, 필요하면 AB2 및 bounded upwind scheme을
  추가해야 합니다.
- 대략적인 explicit 제한은 `max(|u| dt/dx, |v| dt/dy) < 1`과
  `nu dt (1/dx^2 + 1/dy^2) <= 1/2`입니다.
- 정상해 판단 전 grid/time-step independence study가 필요합니다.
- Ghia et al. (1982)의 `u(x=0.5)` 및 `v(y=0.5)` centerline 데이터와 비교해
  정량 검증하는 것을 권장합니다.
- Rhie–Chow 계수는 현재 transient predictor의 `dt`입니다. SIMPLE 계열의
  steady solver로 바꿀 경우 momentum diagonal coefficient `1/a_P` 기반 식으로
  교체해야 합니다.
- Multigrid를 성능 목적으로 발전시킬 때는 grid size를 `2^k` 계열로 택하고,
  restriction/prolongation 및 boundary coarse operator를 별도로 검증하십시오.

테스트에는 세 Poisson solver의 manufactured discrete solution, checkerboard
pressure에 대한 Rhie–Chow 반응, 짧은 cavity run의 mass conservation이 포함되어
있습니다.
