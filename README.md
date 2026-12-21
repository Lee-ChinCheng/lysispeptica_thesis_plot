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
### thesis Fig.6 (v1)
<p align="center">
  <img src="./others/thesis_Fig-6.PNG" alt="thesis_Fig-6" width="878" height="503"/>
</p>

* main flowchart of LysisPeptica ensemble model 
* img path: /others/thesis_Fig-6.PNG
* plotted by Claude

---
### thesis Fig.6 (v2)
<p align="center">
  <img src="./others/thesis_Fig-6v2.PNG" alt="thesis_Fig-6v2" width="878" height="443"/>
</p>

* main flowchart of LysisPeptica ensemble model 
* img path: /others/thesis_Fig-6v2.PNG
* plotted by Claude


---
<p align="center">
  <img src="./test_set/ROC_plot/testsets_roc.png" alt="testsets_roc" width="450" height="438"/>
</p>

* overlapped ROC of two test sets 
* img path: /test_set/ROC_plot/testsets_roc.png 
* plotted by /test_set/ens_plot.py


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
## Model Architectures
### thesis Fig.2

<p align="center">
  <img src="./models/m1_791_836_cnn_zs_5544/structure_img/M1_structure.PNG" alt="M1_structure" width="350" height="396"/>
</p>

* Model 1
* img path: /models/m1_791_836_cnn_zs_5544/structure_img/M1_structure.PNG
* was plotted by ppt

---
### thesis Fig.3

<p align="center">
  <img src="./models/m2_798_796_cnn2_zs_5545/structure_img/M2_structure.PNG" alt="M2_structure" width="350" height="390"/>
</p>

* Model 2
* img path: /models/m2_798_796_cnn2_zs_5545/structure_img/M2_structure.PNG
* was plotted by ppt

---
### thesis Fig.4

<p align="center">
  <img src="./models/m3_763_843_5950_3p1bn_ugml2std/structure_img/M3_structure.PNG" alt="M3_structure" width="350" height="380"/>
</p>

* Model 3
* img path: /models/m3_763_843_5950_3p1bn_ugml2std/structure_img/M3_structure.PNG
* was plotted by ppt

---
### thesis Fig.5


<p align="center">
  <img src="./models/m4_843_750_5041chatt_ugml2std/structure_img/M4_structure.PNG" alt="M4_structure" width="410" height="395"/>
</p>

* Model 4
* img path: /models/m4_843_750_5041chatt_ugml2std/structure_img/M4_structure.PNG
* plotted by ppt



---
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
### thesis Fig.S4

<p align="center">
  <img src="./others/thesis_Fig_S4.png" alt="thesis_Fig_S4" width="450" height="547"/>
</p>

* Concentration-dependent predictions for the Test Set 2 peptides and their relation to the corresponding wet-lab measurements
* img path: /others/thesis_Fig_S4.png
* plotted by Claude

---

<p align="center">
  <img src="./t2_property/img_output/t2_ens.png" alt="t2_ens" width="550" height="454"/>
</p>

* test set 2 linegraph across different concentration level (1,2,4,8,16,32,64 µM)
* img path: /t2_property/img_output/t2_ens.png
* plotted by /t2_property/t2_linegraph.py

---

<p align="center">
  <img src="./t2_correlation/img_output/t2_corr_504.png" alt="t2_corr_504" width="450" height="466"/>
</p>

* test set 2 predicted score(0~1) vs actual hemolysis%
* img path: /t2_correlation/img_output/t2_corr_504.png
* plotted by /t2_correlation/corplot.py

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



