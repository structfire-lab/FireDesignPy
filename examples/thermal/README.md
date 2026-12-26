# Check a two-face heat flux table

With FireDesignPy installed, run the example from the repository root.

```sh
python -m examples.thermal.face_inputs
```

Enter one interval mean per face in W/m². The reference temperature is 20 °C.
Positive values represent heat flowing into the section. Both intervals include
the right endpoint. At 2 s the bottom value is still 300 W/m².

| Interval (s) | Bottom (W/m²) | Side (W/m²) |
| --- | ---: | ---: |
| (0, 2] | 300 | −100 |
| (2, 5] | 100 | 40 |

Multiply each mean by its duration in seconds and add the terms in each column.
The bottom gives 2 × 300 + 3 × 100 = 900 J/m². The side gives
2 × (−100) + 3 × 40 = −80 J/m².

```text
bottom +900 J/m2
side -80 J/m2
```

The [example](face_inputs.py) checks the declared column order, reference
temperature and interval boundaries against the table above. A missing final
row and boundary can leave a valid shorter table, so this check matters.
A swapped pair of values with unchanged labels still needs a source check.
The integral describes exposure at the specified reference temperature.
Actual surface heat transfer depends on the evolving surface temperature.

## 두 면의 열유속 입력 검산

각 행은 시간 구간, 각 열은 하부면과 측면에 대응합니다. 20 °C를 기준으로
단면에 들어오는 열유속을 양수로 입력합니다. 구간 평균에 지속시간 2초와
3초를 각각 곱해 더하면 하부면은 +900 J/m², 측면은 −80 J/m²입니다.

마지막 행과 종료 시각을 함께 빼면 배열 크기만으로 누락을 찾기 어렵습니다.
예제에서는 미리 정한 시각과 면 순서도 대조합니다. 열 이름을 둔 채 값만
바꾼 경우에는 원자료를 확인해야 합니다. 이 적분값으로 실제 표면의
순유입 열량이나 강재 온도를 판단할 수 없습니다.
