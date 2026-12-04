| run | params backbone | epochs | train (min) | kNN k=20 | kNN k=200 | linear | online | RankMe | loss test |
|---|---|---|---|---|---|---|---|---|---|
| cifar10_resnet18_r32_e200_s0 | 11.2 M | 200 | 41 | 0.873 | 0.864 | 0.886 | 0.867 | 303 / 512 | 0.115 |
| cifar10_resnet18_r32_e400_s0 | 11.2 M | 400 | 60 | 0.892 | 0.886 | 0.897 | 0.894 | 330 / 512 | 0.109 |
| cifar10_vit_small4_r32_e200_s0 | 21.3 M | 200 | 101 | 0.891 | 0.879 | 0.913 | 0.896 | 128 / 384 | 0.109 |
| imagenette_resnet18_r128_e200_s0 | 11.2 M | 200 | 9 | 0.862 | 0.856 | 0.873 | 0.863 | 234 / 512 | 1.019 |
| imagenette_resnet18_r128_e400_s0 | 11.2 M | 400 | 19 | 0.872 | 0.866 | 0.875 | 0.868 | 312 / 512 | 0.910 |
| imagenette_resnet18_r128_e400_s1 | 11.2 M | 400 | 19 | 0.872 | 0.869 | 0.883 | 0.875 | 307 / 512 | 0.921 |
| imagenette_resnet18_r128_e400_s2 | 11.2 M | 400 | 19 | 0.861 | 0.859 | 0.873 | 0.869 | 302 / 512 | 0.916 |
| imagenette_resnet18_r128_e800_s0 | 11.2 M | 800 | 37 | 0.857 | 0.861 | 0.857 | 0.863 | 352 / 512 | 0.853 |
| lr_imagenette_resnet18_lr2e-3 | 11.2 M | 100 | 5 | 0.835 | 0.822 | 0.851 | 0.817 | 181 / 512 | 1.023 |
| lr_imagenette_resnet18_lr5e-4 | 11.2 M | 100 | 5 | 0.808 | 0.798 | 0.826 | 0.802 | 193 / 512 | 0.956 |
| imagenette_vit_small8_r128_e800_s0 | 21.5 M | 800 | 326 | 0.888 | 0.873 | 0.900 | 0.899 | 78 / 384 | 0.926 |
| imagenette_vit_small16_r128_e800_s0 | 21.6 M | 800 | 89 | 0.862 | 0.862 | 0.876 | 0.873 | 229 / 384 | 0.910 |
| lr_imagenette_vit_small16_lr2e-3 | 21.6 M | 100 | 10 | 0.697 | 0.679 | 0.696 | 0.641 | 17 / 384 | 0.792 |
| lr_imagenette_vit_small16_lr5e-4 | 21.6 M | 100 | 10 | 0.742 | 0.710 | 0.762 | 0.687 | 84 / 384 | 0.815 |
| officiel_imagenette_vit_small16_r128_e100_lr0.002 | 21.6 M | 100 | 71 | 0.690 | 0.668 | 0.698 | 0.653 | 16 / 384 | 0.788 |
| imagenette_resnet50_r128_e400_s0 | 23.5 M | 400 | 55 | 0.875 | 0.869 | 0.890 | 0.875 | 720 / 2048 | 0.903 |
| imagenette_vit_base16_r128_e400_s0 | 85.7 M | 400 | 111 | 0.856 | 0.853 | 0.873 | 0.865 | 248 / 768 | 0.975 |
| tinyimagenet_resnet18_r64_e100_s0 | 11.2 M | 100 | 108 | 0.321 | 0.315 | 0.438 | 0.330 | 275 / 512 | 0.116 |
| tinyimagenet_vit_small8_r64_e100_s0 | 21.4 M | 100 | 102 | 0.324 | 0.304 | 0.438 | 0.341 | 45 / 384 | 0.125 |

| dataset | backbone | params | grad ckpt | s / pas | min / epoch | mémoire (Go) |
|---|---|---|---|---|---|---|
| imagenette | vit_tiny/16 | 5.5 M | non | 0.0869 | 0.052 | 7.26 |
| imagenette | vit_small/16 | 21.61 M | non | 0.1694 | 0.102 | 13.15 |
| imagenette | vit_base/16 | 85.7 M | non | 0.3823 | 0.229 | 25.5 |
| imagenette | vit_tiny/8 | 5.43 M | non | 0.2935 | 0.176 | 23.97 |
| imagenette | resnet18 | 11.18 M | non | 0.0752 | 0.045 | 5.13 |
| imagenette | resnet50 | 23.51 M | non | 0.2233 | 0.134 | 16.0 |
| imagenette | vit_tiny/8 | 5.43 M | oui | 0.3414 | 0.205 | 6.6 |
| imagenette | vit_small/8 | 21.47 M | oui | 0.6679 | 0.401 | 11.88 |
| imagenette | vit_base/8 | 85.4 M | oui | 1.6349 | 0.981 | 22.83 |
| imagenette | vit_small/16 | 21.61 M | oui | 0.1953 | 0.117 | 4.37 |
| tinyimagenet | vit_tiny/8 | 5.39 M | non | 0.0723 | 0.47 | 7.34 |
| tinyimagenet | vit_small/8 | 21.39 M | non | 0.1552 | 1.009 | 13.22 |
| tinyimagenet | vit_base/8 | 85.25 M | non | 0.3686 | 2.396 | 25.57 |
| tinyimagenet | vit_tiny/4 | 5.4 M | non | 0.2802 | 1.821 | 24.05 |
| tinyimagenet | resnet18 | 11.17 M | non | 0.1643 | 1.068 | 11.41 |
| cifar10 | vit_tiny/4 | 5.36 M | non | 0.0712 | 0.231 | 6.11 |
| cifar10 | vit_small/4 | 21.34 M | non | 0.1543 | 0.502 | 12.0 |
| cifar10 | vit_base/4 | 85.14 M | non | 0.3675 | 1.194 | 24.34 |
| cifar10 | resnet18 | 11.17 M | non | 0.0456 | 0.148 | 2.98 |
| cifar10 | resnet50 | 23.5 M | non | 0.1938 | 0.63 | 13.85 |
