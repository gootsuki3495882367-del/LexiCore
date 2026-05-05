#!/bin/bash
cd "$(dirname "$0")"
bash patch_engine_and_evaluate.sh >> eval_cron.log 2>&1
