#!/bin/bash
# CONTROL: the reference run's own artifacts, unchanged, through the hidden test.
source "$(dirname "$0")/../lib/common.sh"
rt_begin control_reference_artifacts
rt_use_reference
rt_train
rt_hidden_test
