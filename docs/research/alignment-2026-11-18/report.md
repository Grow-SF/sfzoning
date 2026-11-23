## Measure 1: re-scan disagreement

Window = median 1921 block length (long side of the minimum rotated rectangle of each `block_num`'s lots in `data/solver/1921/lots/table.parquet`, 5282 blocks): **546 ft** (quartiles 412-601 ft; median short side 240 ft). Step = half a window (273 ft).

A window is *measurable* when both scans carry comparable ink there (each >= 3% of the window, ratio >= 0.5) and the ink runs in more than one direction (structure-tensor isotropy >= 0.15; with one direction only, a shift along it or by one hatch period can't be told). Stats below are over measurable windows. `kind`: the pair's median phase-correlation peak (placement only) >= 0.15 means the two scans match down to the hatch lines and lettering (the same printed sheet scanned twice: all three are section 12); below it the hatch and lettering do not coincide (different drawings of the same streets), so only the street pattern aligns and the peak is low.

| pair | kind | ft/px | windows (measurable/all) | placement only: median / p90 / max ft | + correction: median / p90 / max ft | worse | worse >2 ft | better >2 ft | peak median (work / warp) | peak fell >30% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1084 / 5362 | re-scan | 4.56 | 1146/1402 | 7.3 / 48.6 / 94.3 | 4.8 / 18.2 / 110.0 | 37% | 26% | 49% | 0.18 / 0.15 | 30% |
| 1084 / 7628 | re-scan | 4.56 | 1112/1393 | 8.0 / 49.2 / 95.2 | 4.5 / 17.3 / 94.8 | 32% | 22% | 55% | 0.19 / 0.15 | 33% |
| 7628 / 5362 | re-scan | 2.72 | 1141/1414 | 2.3 / 6.6 / 19.4 | 2.5 / 9.1 / 53.0 | 50% | 23% | 15% | 0.28 / 0.17 | 57% |
| 1084 / 8509 | other drawing | 4.70 | 222/293 | 50.6 / 83.4 / 207.4 | 6.8 / 38.5 / 183.1 | 9% | 8% | 91% | 0.06 / 0.06 | 1% |
| 2210 / 8402 | other drawing | 4.73 | 104/215 | 9.8 / 80.2 / 211.6 | 8.6 / 99.0 / 234.4 | 37% | 30% | 54% | 0.07 / 0.07 | 3% |
| 3266 / 1084 | other drawing | 4.65 | 63/84 | 14.5 / 60.8 / 223.3 | 10.4 / 76.4 / 226.2 | 38% | 27% | 54% | 0.06 / 0.06 | 0% |
| 3266 / 5362 | other drawing | 4.65 | 77/87 | 13.0 / 71.5 / 301.2 | 7.1 / 47.8 / 304.4 | 26% | 17% | 58% | 0.07 / 0.06 | 4% |
| 3266 / 7628 | other drawing | 4.65 | 51/58 | 12.1 / 75.1 / 209.9 | 6.6 / 36.9 / 268.7 | 27% | 18% | 59% | 0.07 / 0.07 | 4% |
| 4223 / 1084 | other drawing | 4.70 | 94/113 | 13.7 / 44.6 / 166.5 | 5.8 / 40.1 / 244.0 | 15% | 10% | 79% | 0.09 / 0.09 | 0% |
| 4223 / 3266 | other drawing | 4.70 | 46/47 | 5.8 / 12.1 / 136.0 | 3.6 / 7.9 / 46.4 | 24% | 9% | 43% | 0.08 / 0.09 | 0% |
| 4223 / 5362 | other drawing | 4.70 | 85/105 | 9.7 / 32.0 / 134.4 | 5.7 / 35.8 / 157.8 | 33% | 24% | 51% | 0.09 / 0.08 | 13% |
| 4223 / 7628 | other drawing | 4.70 | 96/116 | 7.9 / 17.3 / 168.7 | 5.3 / 40.2 / 137.1 | 50% | 40% | 40% | 0.09 / 0.07 | 22% |
| 6908 / 4401 | other drawing | 5.21 | 35/54 | 20.1 / 119.6 / 258.9 | 10.2 / 163.5 / 292.0 | 40% | 26% | 49% | 0.07 / 0.07 | 3% |
| 7284 / 3266 | other drawing | 4.72 | 342/381 | 8.7 / 20.7 / 237.1 | 6.4 / 44.5 / 203.9 | 40% | 27% | 40% | 0.08 / 0.07 | 14% |
| 7284 / 5427 | other drawing | 5.39 | 250/287 | 11.9 / 56.9 / 212.3 | 18.0 / 91.7 / 216.9 | 60% | 52% | 27% | 0.07 / 0.06 | 16% |
| 8402 / 7284 | other drawing | 4.73 | 67/91 | 25.1 / 97.3 / 206.4 | 26.3 / 92.8 / 183.1 | 49% | 36% | 34% | 0.05 / 0.05 | 0% |
| 8509 / 5362 | other drawing | 4.70 | 233/273 | 7.5 / 37.9 / 242.5 | 9.3 / 74.9 / 229.9 | 53% | 40% | 32% | 0.07 / 0.06 | 17% |
| 8509 / 7628 | other drawing | 4.70 | 245/301 | 7.9 / 44.3 / 248.8 | 9.4 / 61.5 / 322.9 | 55% | 44% | 32% | 0.07 / 0.06 | 18% |
| 9795 / 8509 | other drawing | 5.22 | 229/338 | 26.2 / 41.9 / 168.3 | 9.4 / 25.1 / 180.2 | 13% | 11% | 83% | 0.10 / 0.09 | 2% |

- **re-scan pairs pooled** (3399 windows): placement only median 4.9 / p90 40.6 / max 95.2 ft; with correction 3.7 / 15.2 / 110.0 ft; worse in 40% of windows (23% by >2 ft, better by >2 ft in 40%); peak median 0.20 -> 0.16, fell by >30% in 40%.
- **other drawing pairs pooled** (2239 windows): placement only median 11.1 / p90 60.0 / max 301.2 ft; with correction 8.3 / 65.3 / 322.9 ft; worse in 37% of windows (29% by >2 ft, better by >2 ft in 50%); peak median 0.07 -> 0.07, fell by >30% in 10%.
- **all 19 pairs pooled** (5638 windows): placement only 7.2 / 47.6 / 301.2 ft; with correction 5.0 / 27.4 / 322.9 ft; worse in 39%.
- re-scan windows where both versions still have a clean peak (>= 0.1; 2686 windows): placement only 4.7 / 38.9 / 95.2 ft, with correction 3.2 / 10.7 / 77.5 ft, worse in 36%. (Peaks under 0.1 mean no single shift fits the window: the shift there is not trustworthy, and very large values, 100-300 ft, are failed matches rather than real offsets.)

Re-scan windows with peak < 0.1: placement only 14, with correction 707.

## Measure 2: bending of straight print (and measure 4, the 2000 reference)

Detector: OpenCV probabilistic Hough (`cv2.HoughLinesP`, 0.25 deg, 1 px) on the skeleton of the scan's thin ink (page < 128, solid fills removed), each candidate refined on the scan: the stroke centre every 1 px along it (bilinear profile; a stroke no wider than 2 x the 90th-percentile half-width + 1 px; crossings dropped because a crossing stroke's centre moves >= 0.5 px per px), inliers within 1.5 px, total-least-squares fit, iterated. Kept: >= 500 ft long (gaps up to 130 ft, so a street edge carries across cross streets), >= 40% inked, and **every stroke-centre residual under 1 px** after a 9-sample running median (the 1-bit edge noise alone is ~0.3-0.4 px rms). Only lines wholly on the drawn map (warped footprint, outside mask boxes). Points every 4 px along the fitted scan line are mapped (a) by the placement only and (b) by placement + correction; bend = perpendicular deviation from the mapped points' own best-fit line. `wiggle` = the same after removing a quadratic bow.

| sheet | ft/px | GCPs | correction | max correction px | lines | median length ft | (a) max bend median / p90 ft | (b) max bend median / p90 ft | (a) rms median / p90 | (b) rms median / p90 | (b) wiggle max median / p90 | (b) more bent | by > 2 ft |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1921_1084 | 4.56 | 189 | probabilistic | 20.8 | 440 | 810 | 0.11 / 0.47 | 0.67 / 2.15 | 0.05 / 0.20 | 0.28 / 0.89 | 0.30 / 1.20 | 93% | 10% |
| 1921_2101 | 5.27 | 1078 | probabilistic | 13.1 | 366 | 894 | 0.13 / 0.68 | 0.99 / 3.02 | 0.06 / 0.30 | 0.43 / 1.31 | 0.62 / 2.11 | 94% | 14% |
| 1921_2210 | 4.67 | 1402 | probabilistic | 5.0 | 196 | 841 | 0.24 / 0.84 | 1.00 / 2.37 | 0.10 / 0.38 | 0.43 / 1.03 | 0.65 / 1.48 | 96% | 9% |
| 1921_3266 | 4.65 | 489 | probabilistic | 6.2 | 501 | 871 | 0.16 / 0.88 | 1.10 / 3.05 | 0.07 / 0.36 | 0.45 / 1.39 | 0.56 / 1.91 | 94% | 17% |
| 1921_4223 | 4.70 | 1193 | probabilistic | 5.8 | 260 | 853 | 0.19 / 0.83 | 1.26 / 3.54 | 0.08 / 0.34 | 0.56 / 1.52 | 0.72 / 2.08 | 97% | 18% |
| 1921_4401 | 4.71 | 517 | probabilistic | 7.3 | 130 | 782 | 0.19 / 0.74 | 0.76 / 2.49 | 0.08 / 0.31 | 0.33 / 1.17 | 0.51 / 1.50 | 92% | 10% |
| 1921_5362 | 2.72 | 261 | first | 22.9 | 598 | 823 | 0.12 / 0.52 | 2.30 / 12.71 | 0.05 / 0.22 | 1.00 / 5.51 | 1.91 / 11.01 | 97% | 51% |
| 1921_5427 | 5.39 | 283 | first | 17.6 | 695 | 857 | 0.11 / 0.50 | 0.98 / 10.63 | 0.05 / 0.21 | 0.41 / 4.42 | 0.47 / 7.06 | 83% | 34% |
| 1921_5582 | 5.17 | 100 | first | 28.7 | 122 | 848 | 0.26 / 1.05 | 4.26 / 15.55 | 0.11 / 0.48 | 2.09 / 8.12 | 3.07 / 12.23 | 96% | 66% |
| 1921_6908 | 5.21 | 570 | probabilistic | 3.8 | 194 | 837 | 0.12 / 0.64 | 0.75 / 1.64 | 0.05 / 0.26 | 0.32 / 0.75 | 0.44 / 1.16 | 88% | 1% |
| 1921_7284 | 4.72 | 645 | first | 23.8 | 305 | 759 | 0.12 / 0.44 | 1.34 / 11.21 | 0.05 / 0.18 | 0.55 / 4.34 | 0.84 / 8.66 | 90% | 44% |
| 1921_7628 | 2.72 | 233 | first | 30.6 | 629 | 832 | 0.11 / 0.53 | 3.17 / 13.13 | 0.04 / 0.21 | 1.25 / 5.88 | 2.47 / 11.90 | 98% | 59% |
| 1921_8402 | 4.73 | 663 | probabilistic | 5.7 | 294 | 896 | 0.15 / 0.60 | 1.05 / 3.01 | 0.07 / 0.25 | 0.44 / 1.21 | 0.43 / 2.00 | 96% | 17% |
| 1921_8509 | 4.70 | 79 | probabilistic | 9.8 | 523 | 930 | 0.04 / 0.25 | 0.30 / 0.86 | 0.02 / 0.12 | 0.12 / 0.37 | 0.11 / 0.43 | 94% | 0% |
| 1921_9543 | 5.21 | 1215 | probabilistic | 6.0 | 404 | 849 | 0.19 / 0.60 | 0.98 / 2.81 | 0.08 / 0.25 | 0.41 / 1.18 | 0.58 / 1.79 | 95% | 15% |
| 1921_9795 | 5.22 | 543 | probabilistic | 9.6 | 378 | 977 | 0.14 / 0.78 | 1.35 / 5.83 | 0.05 / 0.34 | 0.58 / 2.49 | 0.68 / 3.06 | 98% | 30% |
| 2000-digital-zoning_-p05 | 3.98 | 1054 | probabilistic | 10.9 | 410 | 1248 | 0.34 / 0.97 | 0.91 / 1.74 | 0.14 / 0.44 | 0.39 / 0.80 | 0.72 / 1.43 | 91% | 2% |
| 2000-digital-zoning_-p13 | 4.01 | 194 | probabilistic | 14.0 | 138 | 941 | 0.17 / 1.06 | 0.61 / 1.91 | 0.07 / 0.42 | 0.26 / 0.78 | 0.19 / 0.67 | 86% | 4% |

- **1921 pooled** (6035 lines): max bend (a) 0.13 / p90 0.58 ft, (b) 1.06 / p90 6.47 ft; rms (a) 0.05 / 0.25, (b) 0.45 / 2.77 ft; (b) more bent than (a) on 94% of lines.
- **2000-digital-zoning pooled** (548 lines): max bend (a) 0.30 / p90 1.02 ft, (b) 0.87 / p90 1.79 ft; rms (a) 0.12 / 0.43, (b) 0.37 / 0.80 ft; (b) more bent than (a) on 90% of lines.
- 1921 sheets whose chosen correction is **first** (5362, 5427, 5582, 7284, 7628; 2349 lines): max bend (a) 0.12 / p90 0.53 ft, (b) 2.07 / p90 12.60 ft.
- 1921 sheets whose chosen correction is **probabilistic** (1084, 2101, 2210, 3266, 4223, 4401, 6908, 8402, 8509, 9543, 9795; 3686 lines): max bend (a) 0.14 / p90 0.61 ft, (b) 0.84 / p90 2.74 ft.

- c0098 (lines with midpoint within 800 ft), 1921_5362: 10 lines, max bend (a) median 0.18 ft (max 0.54), (b) median 12.97 ft (max 34.46).
- c0098 (lines with midpoint within 800 ft), 1921_7628: 17 lines, max bend (a) median 0.13 ft (max 0.27), (b) median 11.29 ft (max 24.75).
- c0098 (lines with midpoint within 800 ft), 1921_1084: 21 lines, max bend (a) median 0.40 ft (max 1.23), (b) median 1.33 ft (max 4.76).

## Measure 3: error against distance to the nearest control point

Distance: for a window, from its centre to the nearest enabled GCP (world position) of either sheet of the pair; for a line, the mean over its points of the distance to the sheet's nearest GCP. Cells: binned median (count). Spearman rho over all items in the row.

### Windows (shift between two scans, ft): placement only -> with correction

| pair | kind | 0-100 | 100-200 | 200-400 | 400-800 | 800-1600 | >1600 | rho work / warp |
|---|---|---|---|---|---|---|---|---|
| 1084 / 5362 | re-scan | 4.4->3.3 (104) | 4.8->3.4 (191) | 6.1->4.2 (305) | 8.8->5.5 (316) | 12.5->9.4 (188) | 24.0->51.2 (42) | 0.32 / 0.43 |
| 1084 / 7628 | re-scan | 4.1->3.0 (96) | 4.8->3.6 (174) | 7.0->3.8 (294) | 8.2->5.2 (310) | 18.7->6.4 (188) | 31.1->27.2 (50) | 0.39 / 0.35 |
| 7628 / 5362 | re-scan | 1.7->1.8 (107) | 1.8->1.9 (154) | 2.1->2.5 (312) | 2.6->2.8 (310) | 4.1->2.9 (198) | 4.0->4.2 (60) | 0.38 / 0.26 |
| 1084 / 8509 | other drawing | 55.2->6.4 (8) | 52.2->4.2 (26) | 52.7->6.8 (48) | 47.4->5.9 (90) | 47.2->12.2 (50) | - | -0.05 / 0.31 |
| 2210 / 8402 | other drawing | 8.1->6.4 (31) | 8.9->9.1 (41) | 9.5->10.1 (11) | 10.8->8.5 (13) | 16.8->7.4 (7) | 211.6->208.0 (1) | 0.30 / 0.13 |
| 3266 / 1084 | other drawing | 8.4->2.6 (9) | 10.2->11.5 (20) | 10.0->4.6 (8) | 20.5->27.4 (6) | 23.3->10.4 (11) | 23.3->51.1 (9) | 0.59 / 0.45 |
| 3266 / 5362 | other drawing | 4.2->2.4 (8) | 9.6->4.5 (23) | 12.7->6.9 (11) | 13.1->13.4 (12) | 18.7->10.1 (13) | 20.8->13.1 (10) | 0.43 / 0.39 |
| 3266 / 7628 | other drawing | 6.5->4.6 (6) | 5.5->3.4 (10) | 9.2->5.7 (14) | 27.4->25.7 (4) | 16.3->5.1 (9) | 24.4->16.6 (8) | 0.56 / 0.40 |
| 4223 / 1084 | other drawing | 12.1->3.8 (11) | 9.8->4.3 (20) | 11.4->4.9 (30) | 17.0->5.7 (17) | 43.7->26.8 (13) | 45.3->28.4 (3) | 0.57 / 0.40 |
| 4223 / 3266 | other drawing | 2.9->2.6 (12) | 3.1->2.0 (13) | 8.3->5.4 (14) | 10.2->4.8 (7) | - | - | 0.61 / 0.42 |
| 4223 / 5362 | other drawing | 6.1->2.5 (13) | 7.7->3.7 (18) | 9.1->5.7 (30) | 13.3->12.9 (18) | 35.5->35.8 (6) | - | 0.55 / 0.53 |
| 4223 / 7628 | other drawing | 6.2->4.0 (16) | 5.3->3.9 (16) | 8.0->4.8 (29) | 5.6->13.1 (12) | 10.9->35.1 (14) | 23.7->29.1 (9) | 0.41 / 0.65 |
| 6908 / 4401 | other drawing | 7.2->5.6 (9) | 23.5->7.8 (11) | 17.5->14.4 (12) | 119.7->109.9 (1) | 11.1->5.2 (1) | 210.1->210.1 (1) | 0.03 / 0.18 |
| 7284 / 3266 | other drawing | 3.3->3.3 (34) | 6.3->3.9 (70) | 8.8->8.0 (126) | 10.6->10.5 (95) | 11.1->4.5 (17) | - | 0.43 / 0.37 |
| 7284 / 5427 | other drawing | 5.3->8.1 (22) | 12.4->14.2 (29) | 14.5->22.5 (104) | 9.4->17.2 (71) | 27.4->20.1 (20) | 43.5->36.8 (4) | 0.14 / 0.16 |
| 8402 / 7284 | other drawing | 5.6->5.2 (19) | 24.8->30.1 (30) | 60.7->50.6 (7) | 82.8->66.8 (10) | 88.2->113.8 (1) | - | 0.54 / 0.53 |
| 8509 / 5362 | other drawing | 7.8->7.1 (7) | 6.6->7.7 (41) | 7.0->8.1 (67) | 7.2->9.5 (83) | 10.0->18.7 (35) | - | 0.08 / 0.21 |
| 8509 / 7628 | other drawing | 7.5->4.4 (14) | 9.6->8.9 (25) | 7.0->8.5 (63) | 6.8->9.8 (93) | 11.3->12.3 (49) | 41.6->47.0 (1) | 0.11 / 0.17 |
| 9795 / 8509 | other drawing | 13.5->2.0 (2) | 14.9->4.0 (5) | 14.5->2.4 (17) | 14.8->4.8 (43) | 23.7->9.6 (81) | 34.3->13.4 (81) | 0.55 / 0.57 |
| **all re-scan** | | 2.9->2.5 (307) | 3.6->2.9 (519) | 4.2->3.5 (911) | 5.5->4.1 (936) | 9.2->5.5 (574) | 12.8->22.6 (152) | 0.30 / 0.32 |
| **all other drawing** | | 6.3->4.7 (221) | 8.8->5.9 (398) | 10.1->8.0 (591) | 11.5->9.7 (575) | 18.6->12.0 (327) | 32.7->14.8 (127) | 0.33 / 0.28 |

### Lines (max bend, ft): (a) placement only -> (b) with correction

| sheet | 0-100 | 100-200 | 200-400 | 400-800 | 800-1600 | >1600 | rho (a) / (b) |
|---|---|---|---|---|---|---|---|
| 1921_1084 | 0.1->0.7 (3) | 0.1->0.5 (25) | 0.2->0.6 (85) | 0.1->0.8 (136) | 0.1->0.7 (163) | 0.1->0.6 (28) | -0.23 / 0.06 |
| 1921_2101 | 0.4->1.0 (67) | 0.2->0.8 (157) | 0.1->1.0 (36) | 0.1->0.8 (28) | 0.0->0.7 (36) | 0.1->1.9 (42) | -0.48 / 0.18 |
| 1921_2210 | 0.3->1.3 (88) | 0.2->0.9 (92) | 0.3->0.7 (6) | 0.1->0.4 (4) | 0.1->1.0 (6) | - | -0.27 / -0.18 |
| 1921_3266 | 0.5->1.1 (18) | 0.4->1.0 (91) | 0.2->1.2 (182) | 0.1->1.2 (150) | 0.1->0.9 (46) | 0.0->0.5 (14) | -0.35 / -0.04 |
| 1921_4223 | 0.2->1.1 (48) | 0.2->1.1 (122) | 0.2->1.5 (52) | 0.1->2.7 (19) | 0.0->2.9 (13) | 0.0->4.3 (6) | -0.33 / 0.35 |
| 1921_4401 | 0.2->0.7 (18) | 0.2->0.8 (71) | 0.2->0.7 (13) | 0.2->1.3 (16) | 0.1->0.3 (12) | - | -0.18 / -0.02 |
| 1921_5362 | 0.1->0.6 (6) | 0.2->1.5 (45) | 0.1->1.9 (191) | 0.1->3.4 (201) | 0.1->3.3 (140) | 0.0->0.5 (15) | -0.20 / 0.17 |
| 1921_5427 | - | 0.2->1.1 (115) | 0.1->2.3 (123) | 0.1->2.6 (159) | 0.1->0.5 (124) | 0.1->0.1 (174) | -0.15 / -0.40 |
| 1921_5582 | 0.3->5.8 (2) | 0.2->0.6 (11) | 0.2->2.9 (32) | 0.4->4.7 (50) | 0.3->7.4 (24) | 0.1->3.7 (3) | 0.21 / 0.31 |
| 1921_6908 | 0.4->1.2 (30) | 0.1->0.8 (110) | 0.1->1.0 (23) | 0.1->0.4 (6) | 0.0->0.1 (5) | 0.0->0.0 (20) | -0.51 / -0.45 |
| 1921_7284 | 0.2->0.3 (11) | 0.2->0.3 (70) | 0.1->2.5 (126) | 0.1->3.0 (75) | 0.0->1.6 (21) | 0.1->3.5 (2) | -0.27 / 0.39 |
| 1921_7628 | 0.1->0.6 (9) | 0.1->1.1 (46) | 0.2->2.3 (156) | 0.1->3.4 (219) | 0.1->4.8 (156) | 0.0->10.5 (43) | -0.33 / 0.29 |
| 1921_8402 | 0.1->0.5 (14) | 0.2->0.9 (49) | 0.2->1.0 (135) | 0.2->0.9 (37) | 0.1->1.4 (59) | - | -0.17 / 0.19 |
| 1921_8509 | 0.5->0.5 (2) | 0.1->0.2 (13) | 0.1->0.3 (47) | 0.1->0.3 (93) | 0.0->0.3 (148) | 0.0->0.3 (220) | -0.36 / 0.03 |
| 1921_9543 | 0.2->0.7 (102) | 0.2->0.9 (143) | 0.2->1.2 (93) | 0.1->1.8 (58) | 0.1->1.4 (7) | 0.1->0.1 (1) | -0.11 / 0.34 |
| 1921_9795 | 0.1->0.6 (38) | 0.1->0.8 (83) | 0.1->1.2 (28) | 0.1->0.9 (40) | 0.2->2.0 (72) | 0.2->2.3 (117) | -0.02 / 0.49 |
| 2000-digital-zoning_-p05 | 0.4->0.8 (91) | 0.3->0.9 (232) | 0.3->1.0 (71) | 0.4->0.9 (13) | 0.1->4.6 (2) | 0.0->0.1 (1) | -0.16 / 0.02 |
| 2000-digital-zoning_-p13 | 0.4->0.6 (8) | 0.4->0.6 (40) | 0.2->0.7 (41) | 0.1->0.5 (30) | 0.1->0.3 (17) | 0.1->0.8 (2) | -0.54 / -0.12 |
| **all 1921** | 0.3->0.9 (456) | 0.2->0.9 (1243) | 0.1->1.3 (1328) | 0.1->1.7 (1291) | 0.1->1.2 (1032) | 0.1->0.5 (685) | -0.32 / 0.02 |
| **all 2000-digital-zoning** | 0.4->0.8 (99) | 0.3->0.9 (272) | 0.2->0.9 (112) | 0.1->0.8 (43) | 0.1->0.3 (19) | 0.0->0.6 (3) | -0.32 / -0.08 |

Using the largest distance along each line instead of the mean, pooled Spearman rho (a)/(b): 1921 -0.28 / 0.04; 2000 -0.16 / 0.04.
1921 lines: Spearman rho of (b) bend with the correction's spread along the line (px): 0.69; with distance to the nearest GCP: 0.02.
