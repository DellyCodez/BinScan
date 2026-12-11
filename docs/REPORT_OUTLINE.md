# IEEE final report outline

Use the IEEE paper template, maximum 10 pages. This is an outline, not a completed paper.

1. Abstract: waste sorting problem, approach, final dataset, actual findings, impact.
2. Introduction: why waste sorting is difficult, intended users, business value and project scope.
3. Literature Review: prior CNN waste classification and mobile approaches, Phase 2 gap, relevant sources.
4. Methods: NEU-Bin provenance and Phase 3 changes, three-class mapping, fixed splits, preprocessing, augmentation, baseline CNN, MobileNetV2, class weights, training settings, evaluation procedure. Include seed, batch size, optimizer, learning rate, epochs, early stopping, versions, and any fine-tuning used.
5. Results: class distribution, training curves, model comparison, accuracy and macro F1, per-class precision/recall/F1, confusion matrix, phone photo examples if available. Fill with actual results only.
6. Discussion: comparison to literature, why errors occur, data limitations, real-world applicability and local disposal rules.
7. Conclusion and Future Work: what was achieved, limitations, better labels and future deployment.
8. References: IEEE numbered citations. Cite original dataset and MobileNetV2 paper, plus verified Phase 2 sources.

Model comparison table to fill after evaluation:

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | --- | --- | --- |
| CNN | Pending | Pending | Pending |
| MobileNetV2 | Pending | Pending | Pending |

Source notes: NEU-Bin https://github.com/ANKIT7044/NEU-Bin ; MobileNetV2 paper https://arxiv.org/abs/1801.04381 . Verify complete bibliographic details and cite in IEEE format. Do not imply the prototype is a verified disposal authority.
