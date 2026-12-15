## Test set

251 cases of 246 patients, 5 of them with several test scans. In 44 cases the teacher trained on another scan of the same patient. GPU: NVIDIA A100 80GB PCIe. Seeds: 0.

Students: brain-box crop, 128³ windows, overlap 0.5, constant blending, bf16-mixed as in validation. Teacher: its original protocol on the whole volume, fp32. Threshold 0.5, no post-processing. A region absent from the ground truth scores Dice 1 and HD95 0 if predicted absent, else 0 and 373.13 mm.

| Model | Parameters |
| --- | --- |
| teacher | 62.19 M |
| baseline/0 | 4.70 M |
| distill/0 | 4.70 M |

### Dice, mean (median)

| Model | TC | WT | ET | mean |
| --- | --- | --- | --- | --- |
| teacher | 0.8835 (0.9507) | 0.9139 (0.9363) | 0.8385 (0.9121) | 0.8786 (0.9295) |
| baseline/0 | 0.9054 (0.9606) | 0.9262 (0.9499) | 0.8547 (0.9224) | 0.8954 (0.9399) |
| distill/0 | 0.9033 (0.9573) | 0.9268 (0.9507) | 0.8563 (0.9235) | 0.8955 (0.9385) |

### HD95 in mm, median (mean)

| Model | TC | WT | ET | mean |
| --- | --- | --- | --- | --- |
| teacher | 2.00 (10.20) | 3.61 (9.75) | 1.41 (13.36) | 2.89 (11.10) |
| baseline/0 | 1.41 (7.40) | 2.45 (7.50) | 1.41 (11.47) | 2.08 (8.79) |
| distill/0 | 1.41 (8.68) | 2.45 (7.55) | 1.41 (12.76) | 2.18 (9.66) |

### Dice skipping absent regions (MONAI's rule, as the published 0.8854)

| Model | TC | WT | ET | mean |
| --- | --- | --- | --- | --- |
| teacher | 0.8906 | 0.9139 | 0.8549 | 0.8865 |
| baseline/0 | 0.9086 | 0.9262 | 0.8675 | 0.9008 |
| distill/0 | 0.9066 | 0.9268 | 0.8691 | 0.9008 |

Teacher, mean Dice under MONAI's rule: 0.8865 here, 0.8865 in the teacher check (largest change in one case and region: 0.0006).

### Absent regions

Absent from the ground truth: TC 2, WT 0, ET 6.

| Model | TC false alarms | WT false alarms | ET false alarms | TC misses | WT misses | ET misses |
| --- | --- | --- | --- | --- | --- | --- |
| teacher | 2 | 0 | 5 | 1 | 0 | 1 |
| baseline/0 | 1 | 0 | 4 | 1 | 1 | 1 |
| distill/0 | 1 | 0 | 4 | 2 | 1 | 2 |

### Mean Dice by patient group

| Model | All 251 | 44 teacher saw the patient | Other 207 |
| --- | --- | --- | --- |
| teacher | 0.8786 | 0.8680 | 0.8809 |
| baseline/0 | 0.8954 | 0.8696 | 0.9009 |
| distill/0 | 0.8955 | 0.8617 | 0.9026 |

### Distilled minus baseline

Paired by case, averaged over seeds. Mean difference with a 95% patient-bootstrap interval, then the two-sided Wilcoxon signed-rank p. Primary: mean Dice over the three regions, alpha 0.05. For HD95 a negative difference favours distillation. The teacher is descriptive only.

| Comparison | Cases | Patients | Difference [interval] | p | Holm p |
| --- | --- | --- | --- | --- | --- |
| **Primary: mean Dice** | 251 | 246 | +0.0000 [-0.0042, +0.0043] | 0.496 |  |
| TC dice | 251 | 246 | -0.0021 [-0.0060, +0.0013] | 0.489 | 1 |
| WT dice | 251 | 246 | +0.0006 [-0.0014, +0.0027] | 0.958 | 1 |
| ET dice | 251 | 246 | +0.0015 [-0.0103, +0.0133] | 0.0837 | 0.502 |
| TC hd95 | 251 | 246 | +1.2809 [-0.3838, +4.3290] | 0.374 | 1 |
| WT hd95 | 251 | 246 | +0.0507 [-0.5169, +0.5521] | 0.992 | 1 |
| ET hd95 | 251 | 246 | +1.2828 [-3.2876, +6.8318] | 0.675 | 1 |
| Check: per-patient means | 246 | 246 | +0.0000 [-0.0043, +0.0044] | 0.445 |  |
| Check: teacher saw the patient | 44 | 44 | -0.0079 [-0.0247, +0.0017] | 0.53 |  |
| Check: other patients | 207 | 202 | +0.0017 [-0.0017, +0.0062] | 0.671 |  |
| Seed 0: mean Dice | 251 | 246 | +0.0000 [-0.0042, +0.0043] | 0.496 |  |

One seed per arm: the test covers these two trained models only. It cannot show whether distillation would win again on retraining, because training variation is not measured.

### Lowest mean Dice per model

- teacher: BraTS-GLI-00331-000 (0.209), BraTS-GLI-00731-001 (0.265), BraTS-GLI-01486-000 (0.313), BraTS-GLI-00017-001 (0.316), BraTS-GLI-01666-000 (0.385)
- baseline/0: BraTS-GLI-00753-001 (0.000), BraTS-GLI-00731-001 (0.269), BraTS-GLI-00331-000 (0.313), BraTS-GLI-00540-001 (0.365), BraTS-GLI-01486-000 (0.527)
- distill/0: BraTS-GLI-00753-001 (0.000), BraTS-GLI-00731-001 (0.264), BraTS-GLI-00017-001 (0.317), BraTS-GLI-00540-001 (0.370), BraTS-GLI-00331-000 (0.397)
