# R1D, two arms, centred: zone reachability for the peg task

224 evaluations (212 valid) from `results/zones.jsonl`: arm (right / left) x board distance [0.24, 0.27, 0.3, 0.33] m (board centre ahead of the waist axis) x shoulder above the table [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5] m x waist [-20.0, 0.0, 20.0, 40.0] deg (+ brings the working shoulder forward). Robot centred on the board; the right arm works y <= +0.04, the left arm y >= -0.04 (board frame). Table 0.75 m: lift = shoulder + 0.24 m.

Grid: 10 rows x 11 columns over the loose area (x 0.32..0.68 near -> far, y +0.20..-0.20 robot-left -> right, 4 cm steps). A cell is covered (`#`) when every peg pose there (lying and standing, every yaw mod 90 in 15 deg steps) has a collision-free grasp, straight down or tilted <= 45 deg about the closing axis; `+` some poses, `.` none.

DoF assumptions: **fixed** one lift height for the whole task, waist 0; **lift** the lift may move between grasps (some height reaches the grasp), waist 0; **lift+waist** both free per grasp.

## Coverage by distance

| board centre ahead of waist | near row ahead of torso | fixed: best shoulder | fixed | lift | lift+waist | rows fully covered (lift+waist) |
|---|---|---|---|---|---|---|
| 0.24 m | -1 cm | 0.40 m | 87 % | 100 % | 100 % | 0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68 |
| 0.27 m | +2 cm | 0.35 m | 82 % | 90 % | 100 % | 0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68 |
| 0.30 m | +5 cm | 0.35 m | 79 % | 87 % | 100 % | 0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68 |
| 0.33 m | +8 cm | 0.35 m | 67 % | 80 % | 100 % | 0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68 |

## Cells covered per row (of 11), lift+waist free

| row x | ahead of waist at each distance | fwd 0.24 | fwd 0.27 | fwd 0.30 | fwd 0.33 |
|---|---|---|---|---|---|
| 0.68 | 42, 45, 48, 51 cm | 11 | 11 | 11 | 11 |
| 0.64 | 38, 41, 44, 47 cm | 11 | 11 | 11 | 11 |
| 0.60 | 34, 37, 40, 43 cm | 11 | 11 | 11 | 11 |
| 0.56 | 30, 33, 36, 39 cm | 11 | 11 | 11 | 11 |
| 0.52 | 26, 29, 32, 35 cm | 11 | 11 | 11 | 11 |
| 0.48 | 22, 25, 28, 31 cm | 11 | 11 | 11 | 11 |
| 0.44 | 18, 21, 24, 27 cm | 11 | 11 | 11 | 11 |
| 0.40 | 14, 17, 20, 23 cm | 11 | 11 | 11 | 11 |
| 0.36 | 10, 13, 16, 19 cm | 11 | 11 | 11 | 11 |
| 0.32 | 6, 9, 12, 15 cm | 11 | 11 | 11 | 11 |

## Which lift heights reach each row (waist 0)

Shoulder heights above the table at which the arm of the zone covers the whole row (every cell `#`):

| row x | fwd 0.24 | fwd 0.27 | fwd 0.30 | fwd 0.33 |
|---|---|---|---|---|
| 0.68 | 0.25, 0.30 | - | - | - |
| 0.64 | 0.40 | 0.30 | - | - |
| 0.60 | 0.35, 0.40, 0.45 | 0.40 | 0.35 | 0.25 |
| 0.56 | 0.40, 0.45, 0.50 | 0.40, 0.45 | 0.40 | - |
| 0.52 | 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45 | 0.40 |
| 0.48 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45 |
| 0.44 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 |
| 0.40 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.20, 0.35, 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 |
| 0.36 | 0.40, 0.45, 0.50 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.30, 0.35, 0.40, 0.45, 0.50 | 0.20, 0.25, 0.35, 0.40, 0.45, 0.50 |
| 0.32 | 0.45, 0.50 | 0.40, 0.45, 0.50 | 0.35, 0.40, 0.45, 0.50 | 0.30, 0.35, 0.40, 0.45, 0.50 |

## Board map, distance 0.24 m

lift fixed at 0.40 m (shoulder above table), waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     +     +     +     .     .     .     .     +     +     .
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     +     +     +     #     #     #     #
```

lift free, waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       #     #     #     #     #     #     #     #     #     #     #
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift and waist free:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       #     #     #     #     #     #     #     #     #     #     #
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

## Board map, distance 0.27 m

lift fixed at 0.35 m (shoulder above table), waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     .     .     .     .     .     .     .     .     .     .
x 0.64       #     #     #     #     +     +     #     #     #     #     #
x 0.60       #     #     +     #     #     #     #     #     #     #     +
x 0.56       #     +     #     #     #     #     #     +     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     +     +     +     #     #     #     #
```

lift free, waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       +     +     +     +     +     .     +     +     +     +     +
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift and waist free:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       #     #     #     #     #     #     #     #     #     #     #
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

## Board map, distance 0.30 m

lift fixed at 0.35 m (shoulder above table), waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     .     .     .     .     .     .     .     .     .     .
x 0.64       .     +     +     +     .     .     .     +     +     +     .
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     +     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift free, waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     .     .     .     .     .     .     .     .     .     .
x 0.64       #     #     #     #     +     +     +     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift and waist free:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       #     #     #     #     #     #     #     #     #     #     #
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

## Board map, distance 0.33 m

lift fixed at 0.35 m (shoulder above table), waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     .     .     .     .     .     .     .     .     .     .
x 0.64       .     .     .     .     .     .     .     .     .     .     .
x 0.60       +     +     +     +     +     .     +     +     +     +     +
x 0.56       #     #     #     #     #     #     #     #     +     +     #
x 0.52       #     #     #     #     #     #     #     #     +     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift free, waist 0:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       .     .     .     .     .     .     .     .     .     .     .
x 0.64       .     .     .     .     .     .     .     .     .     .     .
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

lift and waist free:

```
          +0.20 +0.16 +0.12 +0.08 +0.04 -0.00 -0.04 -0.08 -0.12 -0.16 -0.20
x 0.68       #     #     #     #     #     #     #     #     #     #     #
x 0.64       #     #     #     #     #     #     #     #     #     #     #
x 0.60       #     #     #     #     #     #     #     #     #     #     #
x 0.56       #     #     #     #     #     #     #     #     #     #     #
x 0.52       #     #     #     #     #     #     #     #     #     #     #
x 0.48       #     #     #     #     #     #     #     #     #     #     #
x 0.44       #     #     #     #     #     #     #     #     #     #     #
x 0.40       #     #     #     #     #     #     #     #     #     #     #
x 0.36       #     #     #     #     #     #     #     #     #     #     #
x 0.32       #     #     #     #     #     #     #     #     #     #     #
```

## Socket insertion lines per arm

Grasp families k (closing axis at the socket yaw + k * 90 deg) whose whole line (seated to 10 cm above) is reachable; S straight down, T tilted. Sockets: P4 centre (y 0.00), P8 right (y -0.07), P12 / P16 left (y +0.15).

| distance | arm | DoF | P4 | P8 | P12 | P16 |
|---|---|---|---|---|---|---|
| 0.24 | right | fixed | 0S | 0S | - | 2T |
| 0.24 | right | lift | 0S | 0S | 3S | 2S |
| 0.24 | right | lift+waist | 0S | 0S1S2S3S | 3S | 2S3S |
| 0.24 | left | fixed | 0S | 0S | 3T | - |
| 0.24 | left | lift | 0S | 0S | 0S3S | 0S1S2S3S |
| 0.24 | left | lift+waist | 0S | 0S | 0S2S3S | 0S1S2S3S |
| 0.27 | right | fixed | 0S | 0S | 3S | 2S |
| 0.27 | right | lift | 0S | 0S | 3S | 2S |
| 0.27 | right | lift+waist | 0S3T | 0S1S2T3S | 3S | 2S3T |
| 0.27 | left | fixed | 0S | 0S | 0T | - |
| 0.27 | left | lift | 0S | 0S | 0S3S | 0T1S2S3S |
| 0.27 | left | lift+waist | 0S | 0S | 0S2S3S | 0S1S2S3S |
| 0.30 | right | fixed | 0S | 0S | 3T | 2S |
| 0.30 | right | lift | 0S | 0S | 1T3S | 2S |
| 0.30 | right | lift+waist | 0S | 0S1S3S | 1T3S | 2S |
| 0.30 | left | fixed | 0S | 0S | 0T | 2S3T |
| 0.30 | left | lift | 0S | 0S | 0S3T | 2S3S |
| 0.30 | left | lift+waist | 0S | 0S | 0S2S3S | 0S1S2S3S |
| 0.33 | right | fixed | 0S | 0S | - | 2S |
| 0.33 | right | lift | 0S | 0S | 3T | 2S |
| 0.33 | right | lift+waist | 0S | 0S1S3S | 3S | 2S |
| 0.33 | left | fixed | 0S | 0S | 0T | 2T |
| 0.33 | left | lift | 0S3T | 0S | 0S3T | 2S3S |
| 0.33 | left | lift+waist | 0S1T3T | 0S | 0S2S3S | 0T1S2S3S |

## Invalid evaluations

- robot body hits the table: left fwd 0.24 sh 0.2 waist -20, left fwd 0.24 sh 0.2 waist +0, left fwd 0.24 sh 0.2 waist +20, left fwd 0.24 sh 0.2 waist +40, left fwd 0.24 sh 0.25 waist -20, left fwd 0.24 sh 0.5 waist -20, right fwd 0.24 sh 0.2 waist -20, right fwd 0.24 sh 0.2 waist +0, right fwd 0.24 sh 0.2 waist +20, right fwd 0.24 sh 0.2 waist +40, right fwd 0.24 sh 0.25 waist -20, right fwd 0.24 sh 0.5 waist -20
