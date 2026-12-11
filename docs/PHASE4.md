# Phase 4 plan

Target: finish by Saturday, December 12. Official CS 450 deadline: Sunday, December 13, 2026, 11:59 PM.

## Day 1: Dec 10-11
- Confirm final dataset and its source/permissions. Review a sample of labels from all classes, including bottles and cans.
- Run prepare_data.py and confirm counts. Keep the test set untouched.
- Train the basic CNN and MobileNetV2 with the same splits.
- Save training logs and validation results. Decide if class weights or fine-tuning help based on validation.

## Day 2: Dec 12
- Freeze model settings. Evaluate once on the held-out test set and save real results.
- Try a few new phone photos and record successes and errors separately.
- Make sure the README works from a fresh clone. Arrange instructor access to data and checkpoint.
- Finish and review the IEEE report and team evaluation. Merge tested work into main.

## Branches

- main: shared, reviewed version.
- dataset: data checks, dataset source and label review.
- model-training: CNN/MobileNetV2 training and validation.
- testing: evaluation, confusion matrices, new photos, prediction and optional simple demo.
- final-report: IEEE report and citations.

These are work areas, not assigned roles. Each teammate should choose a task and open a pull request to main when ready. Pull the latest main before integrating.

## Submission checklist

- [ ] GitHub repo is accessible to instructor.
- [ ] Complete reproducible code and data access instructions.
- [ ] Train and evaluate with real outputs.
- [ ] IEEE-format final paper, at most 10 pages.
- [ ] Team evaluation as required by Canvas.
- [ ] One .txt file containing only the GitHub repository link.
- [ ] Verify all files and links before submitting to Canvas.

Code rubric: reproducibility 40%, technical correctness 40%, organization and clarity 20%.
Report rubric: domain motivation 15%, literature review and gap 20%, reproducible methods 30%, results and interpretation 25%, writing and IEEE citations 10%.

The separately supplied CECS 551 rubric uses a different course/date. Use the CS 450 Fall 2026 term project and Canvas assignment as the authority.
