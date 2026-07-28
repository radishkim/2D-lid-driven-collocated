# 2D Lid-Driven Cavity — Collocated Grid

이 코드는 sibling `2D-lid-driven-staggered` solver의 함수 구성과 timestep 순서를
따라 작성한 collocated-grid 버전입니다. Staggered 코드의 AB2 convection,
correction-form Crank–Nicolson diffusion, approximate factorisation TDMA, pressure
projection을 유지하고 collocated grid에 필요한 Rhie–Chow face interpolation과
face-flux projection을 추가했습니다.

## 기본 설정과 배열

`SimulationConfig.nx = ny = 130`은 ghost cell을 포함한 전체 cell-field 배열
크기입니다. 각 방향의 첫 번째와 마지막 index가 ghost이므로 실제 물리 cell은
`128 x 128`입니다.

| 변수 | 역할 | 기본 shape |
|---|---|---:|
| `u`, `v` | 현재 cell-center velocity | `(130, 130)` |
| `up`, `vp` | AB2용 이전 cell velocity | `(130, 130)` |
| `p` | 물리 pressure | `(130, 130)` |
| `phi` | pressure correction | `(130, 130)` |
| `du`, `dv` | TDMA momentum correction | `(130, 130)` |
| `uhat`, `vhat` | projection 전 intermediate velocity | `(130, 130)` |
| `u_face` | x-normal corrected face flux | `(129, 130)` |
| `v_face` | y-normal corrected face flux | `(130, 129)` |
| `up_face`, `vp_face` | AB2용 이전 face flux | face shape과 동일 |

`u_face`, `v_face`는 staggered primary velocity가 아닙니다. Cell-center predictor를
Rhie–Chow interpolation하여 만든 continuity/convection용 보조 face flux입니다.

기본 pressure solver 설정은 다음과 같습니다.

```python
poisson_solver = "sor"
sor_omega = 1.7
sor_tolerance = 1.0e-5
sor_max_iter = 1000
```

## Staggered 코드와 timestep 대응

```text
1. Load parameters
2. Initialise fields
3. Apply initial boundary conditions
4. Time marching
   4-1. Compute u/v momentum RHS
        AB2 convection + explicit CN diffusion half + old pressure gradient
   4-2. Solve momentum correction with x/y TDMA
   4-3. uhat = u + du, vhat = v + dv
   4-3a. Rhie–Chow interpolation            [collocated 추가]
   4-4. Build Poisson RHS from face divergence
   4-5. Solve pressure-correction Poisson equation
   4-6. Project cell velocity and face flux [face projection 추가]
   4-7. Save previous fields and update current fields
   4-8. p <- p + phi
   4-9. Check velocity error and corrected face divergence
5. Return results
```

Momentum correction은 staggered 코드와 같은 형태입니다.

```text
(I - beta_x delta_x)(I - beta_y delta_y) du = rhs_u
beta_x = dt / (2 Re dx^2)
beta_y = dt / (2 Re dy^2)
```

각 factor는 [linalg.py](src/lid_driven/linalg.py)의 짧은 Thomas TDMA로 풉니다.

## Rhie–Chow와 pressure correction

내부 x-face에서 사용하는 식은 다음 형태입니다.

```text
u_face_hat =
    average(uhat_P, uhat_E)
  + d * [average((dp/dx)_P, (dp/dx)_E) - (p_E-p_P)/dx]
```

`d`는 factorised momentum operator diagonal에서 근사한 `dt/a_P`입니다. 같은
`d`를 다음 세 위치에서 사용합니다.

1. Rhie–Chow predicted face flux
2. `Laplacian(phi) = div(U_face_hat)/d`
3. cell velocity와 face flux projection

연속방정식은 cell-center velocity 중앙차분이 아니라 다음 face divergence로
검사합니다.

```text
div(U_face) = (u_e-u_w)/dx + (v_n-v_s)/dy
```

## 실행

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest -q
python scripts/run_cfd.py sor --re 100 --nx 130 --ny 130 --dt 0.005
python scripts/plot_results.py results/data/solution_Re100_130x130_sor.npz
```

## 파일 역할

```text
src/lid_driven/
    config.py          staggered와 같은 기본 설정값 및 dx, dy
    grid.py            collocated cell/face/history 배열 생성
    boundary.py        cell ghost BC, pressure Neumann BC, closed face BC
    diagnostics.py     velocity error, face divergence, 최대 속도
    linalg.py          staggered와 같은 단순 ghost-ended TDMA
    operators.py       AB2 RHS, CN-TDMA, Rhie–Chow, projection, pressure update
    solver.py          staggered의 1~5 순서를 따른 time-marching loop
    poisson/sor.py     lexicographic SOR, 기본 omega=1.7
```

## SOR 주의사항

설정값은 staggered 코드와 동일하게 유지했습니다. `128 x 128` physical grid에서
`omega=1.7`, `sor_max_iter=1000`은 첫 Poisson 문제를 `1e-5`까지 충분히
수렴시키지 못할 수 있습니다. 실제 실행 시 출력되는 `div`를 확인해야 하며,
정확한 mass projection이 필요하면 사용자가 `sor_max_iter`를 늘리거나 기존
`dct`/`multigrid` solver와 비교해야 합니다.
