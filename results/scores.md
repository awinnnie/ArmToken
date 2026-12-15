| run           | task              | metric        |    n |   value | ci               |   diff_vs_baseline |   diff_ci_low |   diff_ci_high |   significant |
|:--------------|:------------------|:--------------|-----:|--------:|:-----------------|-------------------:|--------------:|---------------:|--------------:|
| base          | belebele_hye_Armn | acc           |  900 |  0.2278 | [0.201, 0.257]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | belebele_hye_Armn | acc           |  900 |  0.2533 | [0.227, 0.282]   |             0.0256 |       -0.0144 |         0.0656 |             0 |
| base          | include_armenian  | acc           |  550 |  0.2473 | [0.213, 0.284]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | include_armenian  | acc           |  550 |  0.2618 | [0.227, 0.300]   |             0.0145 |       -0.0382 |         0.0709 |             0 |
| base          | multiblimp_hye    | acc           | 1415 |  0.8615 | [0.843, 0.879]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | multiblimp_hye    | acc           | 1415 |  0.9562 | [0.946, 0.967]   |             0.0947 |        0.0756 |         0.1145 |             1 |
| base          | flores_bpb_hye    | bits_per_byte | 1012 |  1.2322 | [1.219, 1.246]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | flores_bpb_hye    | bits_per_byte | 1012 |  0.9728 | [0.960, 0.985]   |            -0.2594 |       -0.2649 |        -0.2544 |             1 |
| base          | flores_chrf_en_hy | chrf          | 1012 | 11.476  | [11.135, 11.808] |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | flores_chrf_en_hy | chrf          | 1012 | 10.1062 | [9.804, 10.447]  |            -1.3698 |       -1.8226 |        -0.909  |             1 |
| base          | belebele_eng_Latn | acc           |  900 |  0.2489 | [0.221, 0.278]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | belebele_eng_Latn | acc           |  900 |  0.2311 | [0.204, 0.258]   |            -0.0178 |       -0.0567 |         0.0189 |             0 |
| base          | flores_bpb_eng    | bits_per_byte | 1012 |  1.3294 | [1.314, 1.345]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | flores_bpb_eng    | bits_per_byte | 1012 |  1.4181 | [1.402, 1.434]   |             0.0887 |        0.0836 |         0.0941 |             1 |
| base          | western_bpb_hyw   | bits_per_byte |  677 |  1.7468 | [1.722, 1.773]   |           nan      |      nan      |       nan      |           nan |
| 8k-focus-lora | western_bpb_hyw   | bits_per_byte |  677 |  1.4771 | [1.454, 1.502]   |            -0.2697 |       -0.2786 |        -0.2616 |             1 |
