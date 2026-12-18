# Brightfield rims and limits of the grouping test

The optional model, training example and reference use [Makhro et al., Red Blood Cell RedTell Dataset, v3](https://doi.org/10.5281/zenodo.7801430), DSE subset, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example is a lossless conversion of image 1 and a binary union of its labeled regions. The model weights in rims.npz are provided under CC BY 4.0. No endorsement is implied.

## Mask overlap

The compact convolutional network predicts foreground after resampling to about 32 pixels per cell and normalizing local intensity. For this benchmark the supplied diameter was fixed at 56 pixels. The first 42 images in numeric order were used for development and training. The remaining 140 were held out by image, without a donor split. This is a within-dataset evaluation. Compare every proposed outline with the original, especially in overlapping fields. These results do not carry over to an unresolved camera field or another microscope.

| Method | Median foreground Dice on 140 images |
|---|---:|
| Brightfield rims | 0.864 |
| Raw threshold | 0.491 |
| Original processed threshold | 0.447 |
| Local correction with threshold | 0.371 |

## Grouping sensitivity

There are no independently verified adhesion labels. The experimental proxy groups annotated instances by 8-connected foreground and drops groups at the border. This rule depends strongly on annotation spacing. In strict mode only 5 reference images contained contacts. Of 128 images with an estimate, the model reported contacts in 83, including 78 where the reference rule found none. Never accept automatic contacts without reviewing the bridges.

The optional proximity test expands each mask by two cross-shaped steps before grouping, then measures original areas. Among 101 images with eligible estimates the mean absolute error was 1.47 groups per field. For the 82 fields with a group in both sets, mean absolute error of field-average size was 0.48 cells per group and mean projected area error was 1,287 square pixels. These field averages exclude missing values. They are exploratory comparisons, not matched object accuracy or validation of aggregation in blood.

See [per-image results](benchmark/scores.csv). Download dse_data.zip from the source above (MD5 570dec91777dd0c77de008e0a6d81ed3) and place it in benchmark. Set the repository root on PYTHONPATH. From benchmark, run evaluate.py for the comparison or train.py to produce replacement weights in the current directory. The supplied model was trained on CPU. Keep benchmark files separate from private recordings.

### 2.5 bridge filter

The 140 images above were reused to compare settings. This is exploratory model selection, not an independent new test. For each field we compared whether any connected group was reported with whether any complete contact existed under the annotation rule. This does not verify the identity of a particular connection.

| Setting | Eligible fields | Positive predictions on reference-negative fields | Reference-positive fields with a prediction |
|---|---:|---:|---:|
| Off | 128 | 78 of 123 | 5 of 5 |
| Gentle | 130 | 50 of 125 | 4 of 5 |
| Strong | 133 | 19 of 128 | 3 of 5 |

[Scores per field](benchmark/bridges.csv). Median mask Dice stayed around 0.863–0.864. Very few fields had reference contacts. Check the original and restore false cuts. Proximity grouping may reconnect separated cells.