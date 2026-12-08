# Adversarially Robust Feature Learning (ARFL)

## Overview

This repository contains the code and implementation for Adversarially Robust Feature Learning (ARFL). The project aims to improve adversarial robustness of deep learning models against adversarial attacks.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)

## Installation

To clone and run this repository, you'll need Git and Python installed on your computer. From your command line:

```bash
# Clone this repository
git clone https://github.com/usernameoliver/ARFL.git

# Navigate into the repository
cd ARFL 
```

## Usage
plugin the reularization term below to your loss function, and tune the gamma parameter
 
```
from utils import calculate_robustness

reg = calculate_robustness(y_combined, features)
ce = criterion(outputs, y_combined)
loss = ce - gamma * reg
```
