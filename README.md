
---

## `eeg-seizure-detection` README

```markdown
# EEG Seizure Detection

A machine learning pipeline for classifying EEG signal windows using extracted features and a Random Forest model. This project demonstrates how EEG data can be broken into segments and analyzed for neurological state detection.

## Features

- Load EEG data from EDF files
- Split signals into 2-second windows
- Extract features such as mean, standard deviation, min, and max
- Train and evaluate a Random Forest classifier

## Requirements

- Python 3.9+
- mne
- numpy
- scikit-learn

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/eeg-seizure-detection.git
cd eeg-seizure-detection
python3 -m venv .venv
source .venv/bin/activate
pip install mne numpy scikit-learn
