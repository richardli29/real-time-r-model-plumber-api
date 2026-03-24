#!/bin/bash
set -e

R -e 'install.packages(c("plumber", "jsonlite", "randomForest", "caret"), repos="https://cloud.r-project.org")'
