# lysispeptica_thesis_plot
Generating images for the LysisPeptica thesis, helping visualize concepts and results efficiently.

---
### thesis Fig.1

<p align="center">
  <img src="./others/thesis_Fig-1.PNG" alt="thesis_Fig-1" width="878" height="527"/>
</p>

* data preprocessing (applying CD-Hit 1D mode & 2D mode) 
* img path: /others/thesis_Fig-1.PNG
* plotted by ppt


---

## Model Architectures
### thesis Fig.2

<p align="center">
  <img src="./models/m1_791_836_cnn_zs_5544/structure_img/M1_structure.PNG" alt="M1_structure" width="350" height="396"/>
</p>

* Model 1
* img path: /models/m1_791_836_cnn_zs_5544/structure_img/M1_structure.PNG
* plotted by ppt


---

### thesis Fig.3

<p align="center">
  <img src="./models/m2_798_796_cnn2_zs_5545/structure_img/M2_structure.PNG" alt="M2_structure" width="350" height="390"/>
</p>

* Model 2
* img path: /models/m2_798_796_cnn2_zs_5545/structure_img/M2_structure.PNG
* plotted by ppt


---

### thesis Fig.4

<p align="center">
  <img src="./models/m3_763_843_5950_3p1bn_ugml2std/structure_img/M3_structure.PNG" alt="M3_structure" width="350" height="380"/>
</p>

* Model 3
* img path: /models/m3_763_843_5950_3p1bn_ugml2std/structure_img/M3_structure.PNG
* plotted by ppt


---

### thesis Fig.5


<p align="center">
  <img src="./models/m4_843_750_5041chatt_ugml2std/structure_img/M4_structure.PNG" alt="M4_structure" width="410" height="395"/>
</p>

* Model 4
* img path: /models/m4_843_750_5041chatt_ugml2std/structure_img/M4_structure.PNG
* plotted by ppt


---

### thesis Fig.6
<p align="center">
  <img src="./others/thesis_Fig-6v2.PNG" alt="thesis_Fig-6v2" width="878" height="443"/>
</p>

* main flowchart of LysisPeptica ensemble model 
* img path: /others/thesis_Fig-6v2.PNG
* plotted by Claude


---

### thesis Fig.6 (old version)
<p align="center">
  <img src="./others/thesis_Fig-6.PNG" alt="thesis_Fig-6" width="878" height="503"/>
</p>

* main flowchart of LysisPeptica ensemble model 
* img path: /others/thesis_Fig-6.PNG
* plotted by Claude


---
### thesis Fig.7
<p align="center">
  <img src="./others/thesis_Fig-7.png" alt="thesis_Fig-7" width="878" height="351"/>
</p>

* Performance comparison of LysisPeptica and existing prediction tools (HemoPI2, HemoDL, LinearAMP, ToxinPred3.0) on Test Set 1, AUROC and F1-score
* img path: /others/thesis_Fig-7.png
* plotted by Claude


---

### SHAP plots (thesis Fig.8)


<p align="center">
  <img src="./xAI_shap/img_output/thesis_Fig-8.png" alt="thesis_Fig-8" width="450" height="731"/>
</p>

* SHAP feature importance analysis of 4 sub-models in 2 test sets
* img path: /xAI_shap/img_output/thesis_Fig-8.png
* plotted by ppt


---

### SHAP plots (8 individuals)



* Image Path:<br>

|        | test set 1 | test set 2 |
|--------|------------|------------|
| <sub>model1</sub> | <sub>/models/m1_791_836_cnn_zs_5544/shap_img/md1_t1.png</sub> | <sub>/models/m1_791_836_cnn_zs_5544/shap_img/md1_t2.png</sub> |
| <sub>model2</sub> | <sub>/models/m2_798_796_cnn2_zs_5545/shap_img/md2_t1.png</sub>    | <sub>/models/m2_798_796_cnn2_zs_5545/shap_img/md2_t2.png</sub>    |
| <sub>model3</sub> | <sub>/models/m3_763_843_5950_3p1bn_ugml2std/shap_img/md3_t1.png</sub> | <sub>/models/m3_763_843_5950_3p1bn_ugml2std/shap_img/md3_t2.png</sub> |
| <sub>model4</sub> | <sub>/models/m4_843_750_5041chatt_ugml2std/shap_img/md4_t1.png</sub>  | <sub>/models/m4_843_750_5041chatt_ugml2std/shap_img/md4_t2.png</sub>  |
| <sub>ensemble</sub> | <sub>no ensemble model's SHAP plot</sub> | <sub>no ensemble model's SHAP plot</sub> |


* All 8 images were plotted by /xAI_shap/modify_png.py


---

<p align="center">
  <img src="./models/m1_791_836_cnn_zs_5544/shap_img/md1_t1.png" alt="md1_t1" width="450" height="358"/>
</p>

* SHAP analysis of model 1 in test set 1
* img path: /models/m1_791_836_cnn_zs_5544/shap_img/md1_t1.png
* plotted by /xAI_shap/modify_png.py


---

<p align="center">
  <img src="./models/m3_763_843_5950_3p1bn_ugml2std/shap_img/md3_t1.png" alt="md3_t1" width="450" height="361"/>
</p>

* SHAP analysis of model 3 in test set 1
* img path: /models/m3_763_843_5950_3p1bn_ugml2std/shap_img/md3_t1.png
* plotted by /xAI_shap/modify_png.py


---


## Supplementary figures (from the supplementary file)
### thesis Fig.S1

<p align="center">
  <img src="./scatter/img_output/scatter_ugml.png" alt="scatter_ugml" width="480" height="374"/>
</p>
<p align="center">
  <img src="./scatter/img_output/scatter_uM.png" alt="scatter_uM" width="480" height="374"/>
</p>

* Distribution of hemolysis measurements across concentration ranges
* img path: /scatter/img_output/scatter_ugml.png
* plotted by /scatter/data_scatter.py 
* note: /scatter/img_output/scatter_tif.tif was merged by scatter_ugml.png & scatter_uM.png 


---

### thesis Fig.S2
<p align="center">
  <img src="./test_set/ROC_plot/testsets_roc.png" alt="testsets_roc" width="450" height="438"/>
</p>

* overlapped ROC of two test sets 
* img path: /test_set/ROC_plot/testsets_roc.png 
* plotted by /test_set/ens_plot.py


---

### thesis Fig.S3

<p align="center">
  <img src="./others/thesis_Fig_S3.png" alt="thesis_Fig_S3" width="550" height="484"/>
</p>

* Performance comparison of LysisPeptica and existing prediction tools across two independent test sets, (A) AUROC and (B) F1-score
* img path: /others/thesis_Fig_S3.png
* plotted by Claude


---

### thesis Fig.S4

<p align="center">
  <img src="./others/thesis_Fig_S4.png" alt="thesis_Fig_S4" width="450" height="547"/>
</p>

* Concentration-dependent predictions for the Test Set 2 peptides and their relation to the corresponding wet-lab measurements
* img path: /others/thesis_Fig_S4.png
* plotted by Claude


---

### Test set fasta file

* test set 1: /test_set/test_set1_173.fa

* test set 2 (sheep): /test_set/test_set2.fa saved in ELN (node/7928#comment-10895) instead of public Github


---

### Peptide property of Test Set
for thesis writing, this file saved Mass, Net charge, Hydrophobicity, Isoelectric point (pI) of peptide

* test set 1: not necessary

* test set 2 (sheep): /t2_property/t2_property.txt saved in ELN (node/7928#comment-10895) instead of public Github


---

## Ablation study and the other reviewer-requested analyses

Supplementary Tables S4–S8 of the revised submission. Every table below is printed
straight out of the committed analysis output, so running the two commands given
under it reproduces the table exactly as shown.

* tables also appear in: /thesis/supplementary_1124_v4_free_revised.docx (the `thesis/` folder is git-ignored)
* no model is re-trained: all three analyses re-use the frozen per-sample predicted
  probabilities of the four published sub-models
* uncertainty: bootstrap with B = 20,000 and seed 20261123 — class-stratified for
  Test Set 1 (independent peptide–concentration records), peptide-level cluster
  bootstrap for Test Set 2 (18 peptides × 7 concentrations are not independent),
  and paired (same resampled indices for both arms) for every contrast in Table S7
* Test Set 2 sequences are **not** in this repository; the ablation reads only the
  per-sample score files `/models/m*/t2_md1.txt`, and every cell below is a
  performance number
* environment: python 3.10 with numpy, pandas, scipy and scikit-learn, as declared in
  `environment.yml` (the environment used for the runs reported here is the local
  conda env `py310`)
* the scripts locate the repository root from their own path, so the commands can be
  run from any working directory
* print every table at once: `python ablation/print_tables.py`
  (add `--caption` for the captions, `--check` to re-verify the numbers against the
  supplementary document)


---

### Supplementary Table S4 (A)

| <sub>Stratification</sub> | <sub>Subgroup</sub> | <sub>number</sub> | <sub>pos/neg</sub> | <sub>MCC</sub> | <sub>95% CI</sub> | <sub>Balanced accuracy</sub> |
|---|---|---|---|---|---|---|
| <sub>Overall</sub> | <sub>Test Set 1 (all samples)</sub> | <sub>173</sub> | <sub>82/91</sub> | <sub>0.491</sub> | <sub>[0.361, 0.619]</sub> | <sub>0.746</sub> |
| <sub>Similarity-cluster size</sub> | <sub>0 training analogs (T)</sub> | <sub>18</sub> | <sub>6/12</sub> | <sub>0.403</sub> | <sub>[−0.081, 0.791]</sub> | <sub>0.708</sub> |
|  | <sub>1–4 training analogs</sub> | <sub>43</sub> | <sub>21/22</sub> | <sub>0.307</sub> | <sub>[0.024, 0.586]</sub> | <sub>0.653</sub> |
|  | <sub>5–12 training analogs</sub> | <sub>69</sub> | <sub>33/36</sub> | <sub>0.535</sub> | <sub>[0.331, 0.739]</sub> | <sub>0.768</sub> |
|  | <sub>13 or more training analogs (H)</sub> | <sub>43</sub> | <sub>22/21</sub> | <sub>0.631</sub> | <sub>[0.396, 0.861]</sub> | <sub>0.815</sub> |
|  | <sub>Summary</sub> | <sub>Avg-MCC 0.469 \| Worst-MCC 0.307 \| Gap 0.228 \| Jain 0.935</sub> |  |  |  |  |
| <sub>Concentration level</sub> | <sub>C1, below 60.2 µg/mL (H)</sub> | <sub>48</sub> | <sub>21/27</sub> | <sub>0.488</sub> | <sub>[0.231, 0.746]</sub> | <sub>0.741</sub> |
|  | <sub>C2, 60.2–120.1 µg/mL</sub> | <sub>43</sub> | <sub>19/24</sub> | <sub>0.526</sub> | <sub>[0.281, 0.768]</sub> | <sub>0.759</sub> |
|  | <sub>C3, 120.1–180.1 µg/mL</sub> | <sub>30</sub> | <sub>16/14</sub> | <sub>0.598</sub> | <sub>[0.327, 0.866]</sub> | <sub>0.799</sub> |
|  | <sub>C4, 180.1 µg/mL and above (T)</sub> | <sub>52</sub> | <sub>26/26</sub> | <sub>0.395</sub> | <sub>[0.133, 0.632]</sub> | <sub>0.692</sub> |
|  | <sub>Summary</sub> | <sub>Avg-MCC 0.502 \| Worst-MCC 0.395 \| Gap 0.093 \| Jain 0.979</sub> |  |  |  |  |
| <sub>Sequence length</sub> | <sub>10–22 aa (H)</sub> | <sub>122</sub> | <sub>57/65</sub> | <sub>0.489</sub> | <sub>[0.328, 0.639]</sub> | <sub>0.743</sub> |
|  | <sub>23–49 aa (T)</sub> | <sub>51</sub> | <sub>25/26</sub> | <sub>0.502</sub> | <sub>[0.258, 0.731]</sub> | <sub>0.747</sub> |
|  | <sub>Summary</sub> | <sub>Avg-MCC 0.495 \| Worst-MCC 0.489 \| Gap −0.013 \| Jain 1.000</sub> |  |  |  |  |

* Supplementary Table S4 (A). Per-subgroup Matthews correlation coefficient (MCC) of the ensemble model on Test Set 1, with 95% class-stratified bootstrap confidence intervals (B = 20,000). Head and tail subgroups are marked H and T.
* source: Table S4 (A) of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python test_set/mosaic_eval.py          # -> test_set/mosaic_results.json  (~8 s)
python ablation/print_tables.py S4A   # -> the table above
```


---

### Supplementary Table S4 (B)

| <sub>Stratification</sub> | <sub>Ensemble</sub> | <sub>Model 1</sub> | <sub>Model 2</sub> | <sub>Model 3</sub> | <sub>Model 4</sub> |
|---|---|---|---|---|---|
| <sub>Similarity-cluster size</sub> | <sub>0.935</sub> | <sub>0.913</sub> | <sub>0.925</sub> | <sub>0.750</sub> | <sub>0.912</sub> |
| <sub>Concentration level</sub> | <sub>0.979</sub> | <sub>0.986</sub> | <sub>0.953</sub> | <sub>0.889</sub> | <sub>0.980</sub> |
| <sub>Sequence length</sub> | <sub>1.000</sub> | <sub>0.999</sub> | <sub>0.993</sub> | <sub>0.997</sub> | <sub>1.000</sub> |
| <sub>Overall MCC (all 173 samples)</sub> | <sub>0.491</sub> | <sub>0.484</sub> | <sub>0.478</sub> | <sub>0.397</sub> | <sub>0.573</sub> |

* Supplementary Table S4 (B). Jain’s fairness index for the ensemble and for the four individual sub-models, with the aggregate MCC of each model for reference.
* source: Table S4 (B) of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python test_set/mosaic_eval.py          # -> test_set/mosaic_results.json  (~8 s)
python ablation/print_tables.py S4B   # -> the table above
```


---

### Supplementary Table S5 (A)

| <sub>Highest identity to training set</sub> | <sub>#</sub> | <sub>pos/neg</sub> | <sub>MCC</sub> | <sub>95% CI</sub> | <sub>Balanced accuracy</sub> | <sub>AUROC</sub> |
|---|---|---|---|---|---|---|
| <sub>90% and above</sub> | <sub>29</sub> | <sub>16/13</sub> | <sub>0.794</sub> | <sub>[0.582, 1.000]</sub> | <sub>0.899</sub> | <sub>0.904</sub> |
| <sub>80–90%</sub> | <sub>50</sub> | <sub>23/27</sub> | <sub>0.597</sub> | <sub>[0.359, 0.803]</sub> | <sub>0.795</sub> | <sub>0.911</sub> |
| <sub>70–80%</sub> | <sub>30</sub> | <sub>15/15</sub> | <sub>0.136</sub> | <sub>[−0.207, 0.484]</sub> | <sub>0.567</sub> | <sub>0.760</sub> |
| <sub>below 70%</sub> | <sub>64</sub> | <sub>28/36</sub> | <sub>0.434</sub> | <sub>[0.210, 0.652]</sub> | <sub>0.718</sub> | <sub>0.778</sub> |

* Supplementary Table S5 (A). Test Set 1 partitioned by the highest CD-HIT-2D identity at which a training sequence is found, with per-band MCC, 95% class-stratified bootstrap confidence intervals (B = 20,000), balanced accuracy and AUROC for the ensemble model.
* source: Table S5 (A) of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python test_set/homology/homology_eval.py          # -> test_set/homology/homology_results.json  (~5 s)
python ablation/print_tables.py S5A   # -> the table above
```

* note: the identity bands come from `test_set/homology/nov_0.5` ... `nov_0.9`, which are committed; re-making them needs CD-HIT-2D and `bash test_set/homology/run_cdhit2d.sh`


---

### Supplementary Table S5 (B)

| <sub>Subset of Test Set 1</sub> | <sub>#</sub> | <sub>Accuracy</sub> | <sub>MCC</sub> | <sub>95% CI</sub> | <sub>AUROC</sub> |
|---|---|---|---|---|---|
| <sub>All of Test Set 1</sub> | <sub>173</sub> | <sub>0.746</sub> | <sub>0.491</sub> | <sub>[0.361, 0.619]</sub> | <sub>0.846</sub> |
| <sub>Excluding analogs at 90% and above</sub> | <sub>144</sub> | <sub>0.715</sub> | <sub>0.429</sub> | <sub>[0.279, 0.570]</sub> | <sub>0.832</sub> |
| <sub>Excluding analogs at 80% and above</sub> | <sub>94</sub> | <sub>0.670</sub> | <sub>0.344</sub> | <sub>[0.152, 0.534]</sub> | <sub>0.782</sub> |
| <sub>Excluding analogs at 70% and above</sub> | <sub>64</sub> | <sub>0.719</sub> | <sub>0.434</sub> | <sub>[0.206, 0.652]</sub> | <sub>0.778</sub> |
| <sub>Test Set 2 (independent wet-lab)</sub> | <sub>126</sub> | <sub>0.75</sub> | <sub>0.40</sub> | <sub>not computed</sub> | <sub>0.82</sub> |

* Supplementary Table S5 (B). The same metrics after cumulatively discarding the test sequences whose nearest training sequence exceeds the stated identity, with the independent wet-lab Test Set 2 given for comparison.
* source: Table S5 (B) of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python test_set/homology/homology_eval.py          # -> test_set/homology/homology_results.json  (~5 s)
python ablation/print_tables.py S5B   # -> the table above
```


---

### Supplementary Table S6

| <sub>Configuration</sub> | <sub>Accuracy</sub> | <sub>MCC</sub> | <sub>AUROC</sub> | <sub>AUPRC</sub> |
|---|---|---|---|---|
| **Test Set 1 (DBAASP; n = 173, 82 positive / 91 negative)** |  |  |  |  |
| <sub>Model 1 alone (PC6 + CNN, k = 6, 4, 3)</sub> | <sub>0.740 (0.676–0.803)</sub> | <sub>0.484 (0.354–0.612)</sub> | <sub>0.793 (0.723–0.859)</sub> | <sub>0.747 (0.658–0.841)</sub> |
| <sub>Model 2 alone (PC6 + CNN, k = 7, 5, 3)</sub> | <sub>0.740 (0.676–0.803)</sub> | <sub>0.478 (0.349–0.607)</sub> | <sub>0.798 (0.729–0.864)</sub> | <sub>0.748 (0.657–0.846)</sub> |
| <sub>Model 3 alone (PepBERT + MLP)</sub> | <sub>0.699 (0.630–0.769)</sub> | <sub>0.397 (0.257–0.536)</sub> | <sub>0.763 (0.689–0.830)</sub> | <sub>0.728 (0.640–0.816)</sub> |
| <sub>Model 4 alone (PepBERT + channel attention)</sub> | <sub>0.786 (0.723–0.844)</sub> | <sub>0.573 (0.448–0.692)</sub> | <sub>0.844 (0.781–0.900)</sub> | <sub>0.833 (0.757–0.900)</sub> |
| <sub>PC6 representation only (Models 1 + 2)</sub> | <sub>0.769 (0.705–0.832)</sub> | <sub>0.537 (0.409–0.664)</sub> | <sub>0.807 (0.737–0.871)</sub> | <sub>0.754 (0.664–0.855)</sub> |
| <sub>PepBERT representation only (Models 3 + 4)</sub> | <sub>0.780 (0.717–0.838)</sub> | <sub>0.561 (0.436–0.682)</sub> | <sub>0.835 (0.771–0.892)</sub> | <sub>0.815 (0.737–0.886)</sub> |
| <sub>Leave out Model 1 (Models 2 + 3 + 4)</sub> | <sub>0.769 (0.705–0.827)</sub> | <sub>0.539 (0.413–0.664)</sub> | <sub>0.849 (0.788–0.903)</sub> | <sub>0.837 (0.761–0.903)</sub> |
| <sub>Leave out Model 2 (Models 1 + 3 + 4)</sub> | <sub>0.780 (0.717–0.838)</sub> | <sub>0.566 (0.441–0.684)</sub> | <sub>0.845 (0.783–0.900)</sub> | <sub>0.828 (0.755–0.893)</sub> |
| <sub>Leave out Model 3 (Models 1 + 2 + 4)</sub> | <sub>0.746 (0.682–0.809)</sub> | <sub>0.492 (0.362–0.619)</sub> | <sub>0.842 (0.781–0.898)</sub> | <sub>0.831 (0.755–0.897)</sub> |
| <sub>Leave out Model 4 (Models 1 + 2 + 3)</sub> | <sub>0.728 (0.659–0.792)</sub> | <sub>0.456 (0.320–0.587)</sub> | <sub>0.825 (0.761–0.885)</sub> | <sub>0.794 (0.707–0.875)</sub> |
| <sub>Full ensemble (Models 1–4; LysisPeptica)</sub> | <sub>0.746 (0.682–0.809)</sub> | <sub>0.491 (0.361–0.619)</sub> | <sub>0.846 (0.785–0.901)</sub> | <sub>0.829 (0.751–0.898)</sub> |
| **Test Set 2 (wet-lab; 18 peptides × 7 concentrations = 126 records, 27 positive / 99 negative)** |  |  |  |  |
| <sub>Model 1 alone (PC6 + CNN, k = 6, 4, 3)</sub> | <sub>0.722 (0.595–0.841)</sub> | <sub>0.387 (0.208–0.555)</sub> | <sub>0.836 (0.764–0.916)</sub> | <sub>0.617 (0.431–0.805)</sub> |
| <sub>Model 2 alone (PC6 + CNN, k = 7, 5, 3)</sub> | <sub>0.722 (0.587–0.841)</sub> | <sub>0.367 (0.217–0.531)</sub> | <sub>0.796 (0.713–0.895)</sub> | <sub>0.529 (0.378–0.746)</sub> |
| <sub>Model 3 alone (PepBERT + MLP)</sub> | <sub>0.825 (0.746–0.897)</sub> | <sub>0.481 (0.266–0.668)</sub> | <sub>0.843 (0.713–0.953)</sub> | <sub>0.686 (0.422–0.886)</sub> |
| <sub>Model 4 alone (PepBERT + channel attention)</sub> | <sub>0.714 (0.571–0.841)</sub> | <sub>0.278 (0.045–0.525)</sub> | <sub>0.750 (0.642–0.868)</sub> | <sub>0.442 (0.230–0.673)</sub> |
| <sub>PC6 representation only (Models 1 + 2)</sub> | <sub>0.730 (0.603–0.841)</sub> | <sub>0.397 (0.227–0.558)</sub> | <sub>0.819 (0.742–0.908)</sub> | <sub>0.568 (0.434–0.773)</sub> |
| <sub>PepBERT representation only (Models 3 + 4)</sub> | <sub>0.730 (0.587–0.857)</sub> | <sub>0.339 (0.130–0.574)</sub> | <sub>0.787 (0.674–0.897)</sub> | <sub>0.521 (0.265–0.772)</sub> |
| <sub>Leave out Model 1 (Models 2 + 3 + 4)</sub> | <sub>0.754 (0.603–0.881)</sub> | <sub>0.410 (0.186–0.643)</sub> | <sub>0.812 (0.721–0.917)</sub> | <sub>0.536 (0.379–0.788)</sub> |
| <sub>Leave out Model 2 (Models 1 + 3 + 4)</sub> | <sub>0.746 (0.603–0.865)</sub> | <sub>0.362 (0.153–0.598)</sub> | <sub>0.823 (0.718–0.925)</sub> | <sub>0.561 (0.343–0.807)</sub> |
| <sub>Leave out Model 3 (Models 1 + 2 + 4)</sub> | <sub>0.754 (0.611–0.881)</sub> | <sub>0.448 (0.234–0.664)</sub> | <sub>0.801 (0.711–0.908)</sub> | <sub>0.490 (0.354–0.792)</sub> |
| <sub>Leave out Model 4 (Models 1 + 2 + 3)</sub> | <sub>0.770 (0.651–0.873)</sub> | <sub>0.451 (0.281–0.616)</sub> | <sub>0.839 (0.766–0.922)</sub> | <sub>0.613 (0.449–0.797)</sub> |
| <sub>Full ensemble (Models 1–4; LysisPeptica)</sub> | <sub>0.746 (0.603–0.873)</sub> | <sub>0.399 (0.185–0.616)</sub> | <sub>0.824 (0.739–0.921)</sub> | <sub>0.553 (0.377–0.814)</sub> |

* Supplementary Table S6. Performance of every representation-level and leave-one-model-out configuration of the LysisPeptica ensemble, with 95% bootstrap confidence intervals.
* source: Table S6 of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python ablation/tierA_ablation.py          # -> ablation/tierA_results.json  (~1 min 40 s)
python ablation/print_tables.py S6   # -> the table above
```


---

### Supplementary Table S7

| <sub>Comparison (full ensemble − configuration)</sub> | <sub>Δ AUROC (95% CI)</sub> | <sub>Δ MCC (95% CI)</sub> |
|---|---|---|
| **Test Set 1** |  |  |
| <sub>Model 1 alone (PC6 + CNN, k = 6, 4, 3)</sub> | <sub>+0.053 (+0.019, +0.089) *</sub> | <sub>+0.007 (−0.107, +0.121)</sub> |
| <sub>Model 2 alone (PC6 + CNN, k = 7, 5, 3)</sub> | <sub>+0.048 (+0.012, +0.086) *</sub> | <sub>+0.013 (−0.077, +0.103)</sub> |
| <sub>Model 3 alone (PepBERT + MLP)</sub> | <sub>+0.083 (+0.031, +0.139) *</sub> | <sub>+0.094 (−0.042, +0.232)</sub> |
| <sub>Model 4 alone (PepBERT + channel attention)</sub> | <sub>+0.002 (−0.033, +0.037)</sub> | <sub>−0.083 (−0.184, +0.011)</sub> |
| <sub>PC6 representation only (Models 1 + 2)</sub> | <sub>+0.040 (+0.009, +0.072) *</sub> | <sub>−0.046 (−0.153, +0.060)</sub> |
| <sub>PepBERT representation only (Models 3 + 4)</sub> | <sub>+0.011 (−0.023, +0.046)</sub> | <sub>−0.070 (−0.176, +0.034)</sub> |
| <sub>Leave out Model 1 (Models 2 + 3 + 4)</sub> | <sub>−0.003 (−0.017, +0.010)</sub> | <sub>−0.049 (−0.120, +0.020)</sub> |
| <sub>Leave out Model 2 (Models 1 + 3 + 4)</sub> | <sub>+0.002 (−0.016, +0.019)</sub> | <sub>−0.075 (−0.159, +0.005)</sub> |
| <sub>Leave out Model 3 (Models 1 + 2 + 4)</sub> | <sub>+0.004 (−0.009, +0.017)</sub> | <sub>−0.001 (−0.058, +0.054)</sub> |
| <sub>Leave out Model 4 (Models 1 + 2 + 3)</sub> | <sub>+0.021 (+0.004, +0.039) *</sub> | <sub>+0.034 (−0.038, +0.112)</sub> |
| **Test Set 2** |  |  |
| <sub>Model 1 alone (PC6 + CNN, k = 6, 4, 3)</sub> | <sub>−0.012 (−0.064, +0.035)</sub> | <sub>+0.012 (−0.090, +0.145)</sub> |
| <sub>Model 2 alone (PC6 + CNN, k = 7, 5, 3)</sub> | <sub>+0.028 (−0.045, +0.083)</sub> | <sub>+0.032 (−0.149, +0.227)</sub> |
| <sub>Model 3 alone (PepBERT + MLP)</sub> | <sub>−0.019 (−0.127, +0.111)</sub> | <sub>−0.082 (−0.257, +0.089)</sub> |
| <sub>Model 4 alone (PepBERT + channel attention)</sub> | <sub>+0.074 (+0.016, +0.146) *</sub> | <sub>+0.121 (−0.042, +0.312)</sub> |
| <sub>PC6 representation only (Models 1 + 2)</sub> | <sub>+0.005 (−0.053, +0.051)</sub> | <sub>+0.002 (−0.134, +0.167)</sub> |
| <sub>PepBERT representation only (Models 3 + 4)</sub> | <sub>+0.037 (−0.027, +0.113)</sub> | <sub>+0.060 (−0.102, +0.210)</sub> |
| <sub>Leave out Model 1 (Models 2 + 3 + 4)</sub> | <sub>+0.011 (−0.008, +0.033)</sub> | <sub>−0.011 (−0.072, +0.034)</sub> |
| <sub>Leave out Model 2 (Models 1 + 3 + 4)</sub> | <sub>+0.001 (−0.032, +0.046)</sub> | <sub>+0.038 (+0.000, +0.096)</sub> |
| <sub>Leave out Model 3 (Models 1 + 2 + 4)</sub> | <sub>+0.022 (+0.002, +0.044) *</sub> | <sub>−0.049 (−0.179, +0.032)</sub> |
| <sub>Leave out Model 4 (Models 1 + 2 + 3)</sub> | <sub>−0.015 (−0.054, +0.017)</sub> | <sub>−0.052 (−0.169, +0.058)</sub> |

* Supplementary Table S7. Paired bootstrap contrasts between the full ensemble and each reduced configuration. A positive value favours the full ensemble; an asterisk marks an interval that excludes zero.
* source: Table S7 of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python ablation/tierA_ablation.py          # -> ablation/tierA_results.json  (~1 min 40 s)
python ablation/print_tables.py S7   # -> the table above
```


---

### Supplementary Table S8

| <sub>Configuration</sub> | <sub>AUROC Test 1</sub> | <sub>AUROC Test 2</sub> | <sub>Worst-case AUROC</sub> | <sub>MCC Test 1</sub> | <sub>MCC Test 2</sub> | <sub>Worst-case MCC</sub> |
|---|---|---|---|---|---|---|
| <sub>Model 1 alone (PC6 + CNN, k = 6, 4, 3)</sub> | <sub>0.793</sub> | <sub>0.836</sub> | <sub>0.793</sub> | <sub>0.484</sub> | <sub>0.387</sub> | <sub>0.387</sub> |
| <sub>Model 2 alone (PC6 + CNN, k = 7, 5, 3)</sub> | <sub>0.798</sub> | <sub>0.796</sub> | <sub>0.796</sub> | <sub>0.478</sub> | <sub>0.367</sub> | <sub>0.367</sub> |
| <sub>Model 3 alone (PepBERT + MLP)</sub> | <sub>0.763</sub> | <sub>0.843</sub> | <sub>0.763</sub> | <sub>0.397</sub> | <sub>0.481</sub> | <sub>0.397</sub> |
| <sub>Model 4 alone (PepBERT + channel attention)</sub> | <sub>0.844</sub> | <sub>0.750</sub> | <sub>0.750</sub> | <sub>0.573</sub> | <sub>0.278</sub> | <sub>0.278</sub> |
| <sub>PC6 representation only (Models 1 + 2)</sub> | <sub>0.807</sub> | <sub>0.819</sub> | <sub>0.807</sub> | <sub>0.537</sub> | <sub>0.397</sub> | <sub>0.397</sub> |
| <sub>PepBERT representation only (Models 3 + 4)</sub> | <sub>0.835</sub> | <sub>0.787</sub> | <sub>0.787</sub> | <sub>0.561</sub> | <sub>0.339</sub> | <sub>0.339</sub> |
| <sub>Leave out Model 1 (Models 2 + 3 + 4)</sub> | <sub>0.849</sub> | <sub>0.812</sub> | <sub>0.812</sub> | <sub>0.539</sub> | <sub>0.410</sub> | <sub>0.410</sub> |
| <sub>Leave out Model 2 (Models 1 + 3 + 4)</sub> | <sub>0.845</sub> | <sub>0.823</sub> | <sub>0.823</sub> | <sub>0.566</sub> | <sub>0.362</sub> | <sub>0.362</sub> |
| <sub>Leave out Model 3 (Models 1 + 2 + 4)</sub> | <sub>0.842</sub> | <sub>0.801</sub> | <sub>0.801</sub> | <sub>0.492</sub> | <sub>0.448</sub> | <sub>0.448</sub> |
| <sub>Leave out Model 4 (Models 1 + 2 + 3)</sub> | <sub>0.825</sub> | <sub>0.839</sub> | <sub>0.825</sub> | <sub>0.456</sub> | <sub>0.451</sub> | <sub>0.451</sub> |
| <sub>Full ensemble (Models 1–4; LysisPeptica)</sub> | <sub>0.846</sub> | <sub>0.824</sub> | <sub>0.824</sub> | <sub>0.491</sub> | <sub>0.399</sub> | <sub>0.399</sub> |

* Supplementary Table S8. Worst-case performance across the two test sets (the lower of the two values).
* source: Table S8 of /thesis/supplementary_1124_v4_free_revised.docx
* reproduce:

```bash
conda activate py310
python ablation/tierA_ablation.py          # -> ablation/tierA_results.json  (~1 min 40 s)
python ablation/print_tables.py S8   # -> the table above
```

---
