#!/bin/bash
cd /root/work/eval
PY=/root/work/venv/bin/python; SD=/workspace/sdcpp/build/bin/sd-cli
until grep -q EVALQ_DONE /root/work/eval.log; do sleep 20; done
$PY eval_sdcpp.py --sd $SD --config builds.json --prompts prompts.json --out /root/work/eval/out --only zimage_turbo,ming02 --n 3 || echo "EVALQ2_FAIL"
echo EVALQ2_DONE
