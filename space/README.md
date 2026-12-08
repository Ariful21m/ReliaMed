---
title: ReliaMed
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: true
license: mit
short_description: Calibration, uncertainty and robustness audit for medical AI
tags:
  - medical-imaging
  - calibration
  - conformal-prediction
  - robustness
  - explainable-ai
---

# ReliaMed: reliability audit for medical AI

Audit any classifier's calibration and uncertainty from a CSV of predictions, stress-test medical images with
realistic scanner corruptions (MRI ghosting, bias field, Rician noise, ultrasound speckle), measure segmentation
robustness with Dice and HD95, and check whether saliency maps stay stable.

- Source code and Python package: https://github.com/Ariful21m/ReliaMed
- Author: Ariful Islam · https://ariful21m.github.io

Demo data are synthetic. Uploaded files are processed in memory and not stored. Not a medical device.
